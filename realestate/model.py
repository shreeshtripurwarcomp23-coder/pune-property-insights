from __future__ import annotations

import time
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import logging
import os
import tempfile
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import load_properties

logger = logging.getLogger(__name__)

NUMERIC = ["area_sqft", "bhk", "bathrooms", "year_built", "garage"]
CATEGORICAL = ["locality", "property_type", "transaction", "furnishing", "status"]
FEATURES = NUMERIC + CATEGORICAL


class DenseTabNet(BaseEstimator, RegressorMixin):
    """Small sklearn-compatible adapter for the optional TabNet comparator."""
    def fit(self, x, y):
        from pytorch_tabnet.tab_model import TabNetRegressor
        self.estimator_ = TabNetRegressor(verbose=0, seed=42)
        self.estimator_.fit(np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32).reshape(-1, 1), max_epochs=120, patience=15, batch_size=256, virtual_batch_size=128)
        return self

    def predict(self, x):
        return self.estimator_.predict(np.asarray(x, dtype=np.float32)).reshape(-1)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_


class ModelService:
    VERSION = 7

    def __init__(self, data_path: Path):
        self.data_path = data_path
        optional = []
        for distribution in ("catboost", "xgboost", "pytorch-tabnet"):
            try:
                installed = package_version(distribution)
            except PackageNotFoundError:
                installed = "absent"
            optional.append(f"{distribution}-{installed}")
        stack = f"sklearn-{sklearn.__version__}_numpy-{np.__version__}_joblib-{joblib.__version__}_{'_'.join(optional)}"
        self.artifact = Path(__file__).resolve().parents[1] / "artifacts" / f"valuation_model-{stack}.joblib"
        self._model = None
        self._models = {}
        self._summary = None
        self._lock = threading.Lock()

    @staticmethod
    def _pipeline(estimator):
        prep = ColumnTransformer([
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
            ("locality", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL),
        ])
        return Pipeline([("prepare", prep), ("model", estimator)])

    def _train(self):
        data = load_properties(self.data_path).frame
        x, y = data[FEATURES], data.price.astype(float)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
        x_fit, x_validation, y_fit, y_validation = train_test_split(x_train, y_train, test_size=0.25, random_state=43)
        candidates = [("Random Forest", RandomForestRegressor(n_estimators=240, min_samples_leaf=2, max_features=0.9, random_state=42, n_jobs=-1))]
        try:
            from catboost import CatBoostRegressor
            candidates.append(("CatBoost", CatBoostRegressor(iterations=400, depth=7, learning_rate=0.045, verbose=False, random_seed=42, allow_writing_files=False)))
        except Exception:
            logger.info("CatBoost unavailable; skipping optional estimator")
        try:
            from xgboost import XGBRegressor
            candidates.append(("XGBoost", XGBRegressor(n_estimators=350, max_depth=6, learning_rate=0.04, subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror", random_state=42, n_jobs=-1)))
        except Exception:
            logger.info("XGBoost unavailable; skipping optional estimator")
        try:
            import pytorch_tabnet  # noqa: F401
            candidates.append(("TabNet", DenseTabNet()))
        except Exception:
            logger.info("TabNet unavailable; skipping optional estimator")
        scores, fitted, validation_scores = [], [], []
        for name, estimator in candidates:
            try:
                started = time.perf_counter()
                selection_pipeline = self._pipeline(clone(estimator))
                selection_pipeline.fit(x_fit, y_fit)
                validation_prediction = selection_pipeline.predict(x_validation)
                validation_scores.append((float(mean_absolute_error(y_validation, validation_prediction)), name))

                pipeline = self._pipeline(clone(estimator))
                pipeline.fit(x_train, y_train)
                elapsed = time.perf_counter() - started
                prediction = pipeline.predict(x_test)
                score = {"name": name, "mae": float(mean_absolute_error(y_test, prediction)), "rmse": float(np.sqrt(mean_squared_error(y_test, prediction))), "r2": float(r2_score(y_test, prediction)), "training_seconds": round(elapsed, 2)}
                scores.append(score)
                fitted.append((pipeline, name))
            except Exception:
                logger.exception("Estimator %s failed during training; continuing with other candidates", name)
        if not fitted:
            raise RuntimeError("No available estimator could be trained on this dataset.")
        available = {name for _, name in fitted}
        best_name = min((item for item in validation_scores if item[1] in available), key=lambda item: item[0])[1]
        self._models = {name: pipeline for pipeline, name in fitted}
        self._model = self._models[best_name]
        self._summary = {"selected": best_name, "scores": scores, "train_records": len(x_train), "test_records": len(x_test)}
        self.artifact.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_path = tempfile.mkstemp(prefix=".model-", suffix=".joblib", dir=self.artifact.parent)
        os.close(fd)
        try:
            joblib.dump({"models": self._models, "summary": self._summary, "data_signature": self._data_signature(), "model_version": self.VERSION}, temporary_path)
            os.replace(temporary_path, self.artifact)
        finally:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)

    def _data_signature(self):
        digest = hashlib.sha256()
        with self.data_path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _ensure(self):
        if self._model is None:
            with self._lock:
                if self._model is not None:
                    return
                if self.artifact.exists():
                    try:
                        saved = joblib.load(self.artifact)
                        if saved.get("model_version") == self.VERSION and saved.get("data_signature") == self._data_signature():
                            self._models, self._summary = saved["models"], saved["summary"]
                            self._model = self._models[self._summary["selected"]]
                            return
                    except Exception:
                        logger.warning("Cached model could not be loaded; retraining")
                self._train()

    def metrics(self):
        self._ensure()
        return self._summary

    def available_models(self):
        self._ensure()
        return [score["name"] for score in self._summary["scores"]]

    def _get_model(self, model_name=None):
        self._ensure()
        name = model_name or self._summary["selected"]
        if name not in self._models:
            raise ValueError("Choose an available model from the benchmark.")
        return name, self._models[name]

    def predict(self, record, model_name=None):
        name, model = self._get_model(model_name)
        defaults = {"year_built": 2015, "garage": 0, "property_type": "Flat", "transaction": "Unknown", "furnishing": "Unknown", "status": "Unknown"}
        defaults.update(record)
        value = float(model.predict(pd.DataFrame([defaults], columns=FEATURES))[0])
        return {"estimate_inr": round(value), "estimate_lakh": round(value / 100_000, 2), "model": name}

    def predict_many(self, frame, model_name=None):
        _, model = self._get_model(model_name)
        frame = frame.copy()
        for column in FEATURES:
            if column not in frame:
                frame[column] = {"year_built": 2015, "garage": 0}.get(column, "Unknown")
        return model.predict(frame[FEATURES])
