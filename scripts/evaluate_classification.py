"""Price-band classification evaluation using the application's own PriceBandService.

Reports the holdout metrics of every benchmarked classifier (as shown in /api/overview) and
five-fold stratified cross-validation (shuffled, seed 2026).

Run from the repository root:  python scripts/evaluate_classification.py
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

from realestate.classifier import BAND_NAMES, PriceBandService, price_band
from realestate.data import load_properties
from realestate.model import FEATURES, ModelService

DATA = ROOT / "data" / "properties_scraped.csv"
frame = load_properties(DATA).frame
x, y = frame[FEATURES], price_band(frame.price.astype(float))
print("records", len(frame), "band counts", dict(zip(BAND_NAMES, np.bincount(y).tolist())))

service = PriceBandService(DATA)
summary = service.metrics()
print("selected by validation accuracy:", summary["selected"])
print("HOLDOUT (155 test records)")
for score in summary["scores"]:
    print(f"  {score['name']}: val_acc={score['validation_accuracy']:.3f} acc={score['accuracy']:.3f} "
          f"P={score['precision']:.3f} R={score['recall']:.3f} F1={score['f1']:.3f}")
chosen = next(s for s in summary["scores"] if s["name"] == summary["selected"])
print("confusion matrix of", summary["selected"], chosen["confusion_matrix"])

print("FIVE-FOLD STRATIFIED CV")
folds = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(x, y))
for name, estimator in PriceBandService._candidates():
    pooled = np.zeros(len(y), int)
    accuracies = []
    for train, test in folds:
        model = ModelService._pipeline(clone(estimator)).fit(x.iloc[train], y[train])
        prediction = np.asarray(model.predict(x.iloc[test])).ravel().astype(int)
        pooled[test] = prediction
        accuracies.append(accuracy_score(y[test], prediction))
    f1 = precision_recall_fscore_support(y, pooled, average="macro", zero_division=0)[2]
    print(f"  {name}: CV acc={np.mean(accuracies):.3f} +- {np.std(accuracies, ddof=1):.3f}  pooled macro-F1={f1:.3f}")
