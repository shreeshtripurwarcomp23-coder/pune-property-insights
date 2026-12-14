"""Price-band classification: places a property in the Budget, Mid or Premium band."""
from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data import load_properties
from .model import FEATURES, ModelService

logger = logging.getLogger(__name__)

# Band boundaries in lakh INR: Budget <= 100, Mid in (100, 200], Premium > 200.
BAND_EDGES_LAKH = (100, 200)
BAND_NAMES = ("Budget", "Mid", "Premium")
BAND_RANGES = ("up to ₹100 lakh", "₹100–200 lakh", "above ₹200 lakh")


def price_band(price_inr):
    """Return the band index (0, 1 or 2) for asking prices in rupees."""
    return np.digitize(np.asarray(price_inr, dtype=float) / 100_000, BAND_EDGES_LAKH, right=True)


class PriceBandService:
    VERSION = 1

    def __init__(self, data_path: Path):
        self.data_path = data_path
        optional = []
        for distribution in ("catboost", "xgboost"):
            try:
                installed = package_version(distribution)
            except PackageNotFoundError:
                installed = "absent"
            optional.append(f"{distribution}-{installed}")
        stack = f"sklearn-{sklearn.__version__}_numpy-{np.__version__}_joblib-{joblib.__version__}_{'_'.join(optional)}"
        self.artifact = Path(__file__).resolve().parents[1] / "artifacts" / f"price_band_model-{stack}.joblib"
        self._models = {}
        self._summary = None
        self._lock = threading.Lock()

    @staticmethod
    def _candidates():
        candidates = [
            ("Logistic Regression", LogisticRegression(max_iter=3000)),
            ("KNN", KNeighborsClassifier(n_neighbors=5)),
            ("Decision Tree", DecisionTreeClassifier(random_state=42)),
            ("SVM (RBF)", SVC(kernel="rbf", C=1.0, random_state=42)),
            ("Gradient Boosting", GradientBoostingClassifier(random_state=42)),
            ("Random Forest", RandomForestClassifier(n_estimators=240, min_samples_leaf=2, max_features=0.9, random_state=42, n_jobs=-1)),
        ]
        try:
            from catboost import CatBoostClassifier
            candidates.append(("CatBoost", CatBoostClassifier(iterations=400, depth=7, learning_rate=0.045, verbose=False, random_seed=42, allow_writing_files=False, loss_function="MultiClass")))
        except Exception:
            logger.info("CatBoost unavailable; skipping optional classifier")
        try:
            from xgboost import XGBClassifier
            candidates.append(("XGBoost", XGBClassifier(n_estimators=350, max_depth=6, learning_rate=0.04, subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1, eval_metric="mlogloss")))
        except Exception:
            logger.info("XGBoost unavailable; skipping optional classifier")
        return candidates

    def _data_signature(self):
        digest = hashlib.sha256()
        with self.data_path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _train(self):
        data = load_properties(self.data_path).frame
        x, y = data[FEATURES], price_band(data.price.astype(float))
        # Same split protocol as the price regressors: 80/20 holdout, then 25% of development for validation.
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
        x_fit, x_validation, y_fit, y_validation = train_test_split(x_train, y_train, test_size=0.25, random_state=43)
        scores, validation_scores, fitted = [], [], []
        for name, estimator in self._candidates():
            try:
                validation_model = ModelService._pipeline(clone(estimator)).fit(x_fit, y_fit)
                validation_accuracy = float(accuracy_score(y_validation, np.asarray(validation_model.predict(x_validation)).ravel().astype(int)))
                pipeline = ModelService._pipeline(clone(estimator)).fit(x_train, y_train)
                prediction = np.asarray(pipeline.predict(x_test)).ravel().astype(int)
                precision, recall, f1, _ = precision_recall_fscore_support(y_test, prediction, average="macro", zero_division=0)
                scores.append({"name": name, "accuracy": float(accuracy_score(y_test, prediction)), "precision": float(precision), "recall": float(recall), "f1": float(f1), "validation_accuracy": validation_accuracy, "confusion_matrix": confusion_matrix(y_test, prediction, labels=[0, 1, 2]).tolist()})
                validation_scores.append((validation_accuracy, name))
                fitted.append((pipeline, name))
            except Exception:
                logger.exception("Classifier %s failed during training; continuing with other candidates", name)
        if not fitted:
            raise RuntimeError("No classifier could be trained on this dataset.")
        selected = max(validation_scores, key=lambda item: item[0])[1]
        self._models = {name: pipeline for pipeline, name in fitted}
        self._summary = {"selected": selected, "scores": scores, "bands": [{"name": n, "range": r} for n, r in zip(BAND_NAMES, BAND_RANGES)], "train_records": len(x_train), "test_records": len(x_test)}
        self.artifact.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_path = tempfile.mkstemp(prefix=".band-", suffix=".joblib", dir=self.artifact.parent)
        os.close(fd)
        try:
            joblib.dump({"models": self._models, "summary": self._summary, "data_signature": self._data_signature(), "model_version": self.VERSION}, temporary_path)
            os.replace(temporary_path, self.artifact)
        finally:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)

    def _ensure(self):
        if self._summary is None:
            with self._lock:
                if self._summary is not None:
                    return
                if self.artifact.exists():
                    try:
                        saved = joblib.load(self.artifact)
                        if saved.get("model_version") == self.VERSION and saved.get("data_signature") == self._data_signature():
                            self._models, self._summary = saved["models"], saved["summary"]
                            return
                    except Exception:
                        logger.warning("Cached price-band model could not be loaded; retraining")
                self._train()

    def metrics(self):
        self._ensure()
        return self._summary

    def classify(self, record, model_name=None):
        self._ensure()
        name = model_name or self._summary["selected"]
        if name not in self._models:
            raise ValueError("Choose an available classifier from the benchmark.")
        defaults = {"year_built": 2015, "garage": 0, "property_type": "Flat", "transaction": "Unknown", "furnishing": "Unknown", "status": "Unknown"}
        defaults.update(record)
        frame = pd.DataFrame([defaults], columns=FEATURES)
        model = self._models[name]
        band = int(np.asarray(model.predict(frame)).ravel()[0])
        result = {"model": name, "band": BAND_NAMES[band], "band_index": band, "range": BAND_RANGES[band]}
        if hasattr(model, "predict_proba"):
            probabilities = np.asarray(model.predict_proba(frame))[0]
            result["probabilities"] = {BAND_NAMES[int(label)]: round(float(value), 4) for label, value in zip(model.classes_, probabilities)}
        return result
