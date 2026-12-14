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
names, hold, cv_mean, cv_sd = [], [], [], []
holdout = {sc["name"]: sc["accuracy"] for sc in summary["scores"]}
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
    names.append(name); hold.append(holdout[name] * 100)
    cv_mean.append(np.mean(accuracies) * 100); cv_sd.append(np.std(accuracies, ddof=1) * 100)
    print(f"  {name}: CV acc={np.mean(accuracies):.3f} +- {np.std(accuracies, ddof=1):.3f}  pooled macro-F1={f1:.3f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib not installed; skipping figures/fig_cls.pdf")
plt.rcParams.update({"font.family": "serif", "font.size": 8})
short = {"Logistic Regression": "LR", "KNN": "KNN", "Decision Tree": "DT", "SVM (RBF)": "SVM", "Gradient Boosting": "GB",
         "Random Forest": "RF", "CatBoost": "CB", "XGBoost": "XGB"}
labels = [short.get(n, n) for n in names]
cm = np.array(chosen["confusion_matrix"])
fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.2), gridspec_kw={"width_ratios": [1.5, 1]})
pos, width = np.arange(len(names)), 0.38
ax[0].bar(pos - width / 2, hold, width, color="#2a6fb0", label="Holdout")
ax[0].bar(pos + width / 2, cv_mean, width, yerr=cv_sd, color="#9aa5b1", ecolor="#444", capsize=2,
          error_kw={"lw": .8}, label="5-fold CV")
ax[0].set_xticks(pos); ax[0].set_xticklabels(labels); ax[0].set_ylim(60, 86); ax[0].set_ylabel("Accuracy (%)")
ax[0].set_title("(a) Classifier accuracy", fontsize=8); ax[0].legend(fontsize=7, frameon=False, loc="upper right", ncol=2)
image = ax[1].imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(BAND_NAMES); ax[1].set_yticks(range(3)); ax[1].set_yticklabels(BAND_NAMES)
ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("Actual"); ax[1].set_title("(b) " + summary["selected"], fontsize=8)
for i in range(3):
    for j in range(3):
        ax[1].text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] / cm[i].sum() > .5 else "black")
for side in ("top", "right"):
    ax[0].spines[side].set_visible(False)
plt.tight_layout()
plt.savefig(ROOT / "figures" / "fig_cls.pdf")
print("figures/fig_cls.pdf written")
