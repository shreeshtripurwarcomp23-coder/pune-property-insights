"""Create the paper figure (holdout scatter, holdout MAE, five-fold MAE) from the application's models.

Needs matplotlib (pip install matplotlib). Run from the repository root:  python scripts/make_figures.py
Writes figures/fig_results.pdf and figures/fig_results.png.
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

from realestate.data import load_properties
from realestate.model import FEATURES, ModelService

L = 1e5
frame = load_properties(ROOT / "data" / "properties_scraped.csv").frame
x, y = frame[FEATURES], frame.price.astype(float)
models = {
    "Random Forest": RandomForestRegressor(n_estimators=240, min_samples_leaf=2, max_features=0.9, random_state=42, n_jobs=-1),
    "CatBoost": CatBoostRegressor(iterations=400, depth=7, learning_rate=0.045, verbose=False, random_seed=42, allow_writing_files=False),
    "XGBoost": XGBRegressor(n_estimators=350, max_depth=6, learning_rate=0.04, subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror", random_state=42, n_jobs=-1),
}
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
holdout, predictions = {}, {}
for name, estimator in models.items():
    predictions[name] = ModelService._pipeline(clone(estimator)).fit(x_train, y_train).predict(x_test)
    holdout[name] = mean_absolute_error(y_test, predictions[name]) / L
global_mae = mean_absolute_error(y_test, np.full(len(y_test), y_train.median())) / L
locality_median = y_train.groupby(x_train.locality).median()
locality_pred = x_test.locality.map(locality_median).fillna(y_train.median()).values
locality_mae = mean_absolute_error(y_test, locality_pred) / L

def pooled_mae(splits, name):
    out = np.zeros(len(y))
    for train, test in splits:
        out[test] = ModelService._pipeline(clone(models[name])).fit(x.iloc[train], y.iloc[train]).predict(x.iloc[test])
    return mean_absolute_error(y, out) / L
random_splits = list(KFold(5, shuffle=True, random_state=2026).split(x))
grouped_splits = list(GroupKFold(5).split(x, y, x.locality))
random_cv = {name: pooled_mae(random_splits, name) for name in models}
grouped_cv = {name: pooled_mae(grouped_splits, name) for name in models}

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
BLUE, ORANGE, GREY, DARK = "#0072B2", "#E69F00", "#B8B8B8", "#222222"
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1, 1.1, 1], "wspace": 0.5})
a = ax[0]; limit = [10, 1800]
a.plot(limit, limit, color=GREY, lw=0.8)
a.scatter(y_test / L, predictions["CatBoost"] / L, s=7, color=BLUE, alpha=0.75, linewidths=0)
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(limit); a.set_ylim(limit)
a.set_xlabel("Actual price (lakh INR)"); a.set_ylabel("CatBoost estimate (lakh INR)")
a.set_title("(a) Holdout estimates", fontsize=7.5, loc="left")
b = ax[1]
labels = ["Global median", "Locality median", "Random Forest", "CatBoost", "XGBoost"]
values = [global_mae, locality_mae, holdout["Random Forest"], holdout["CatBoost"], holdout["XGBoost"]]
b.barh(range(5), values, color=[GREY, GREY, BLUE, BLUE, BLUE], height=0.62)
b.set_yticks(range(5)); b.set_yticklabels(labels); b.invert_yaxis(); b.set_xlim(0, 100)
for i, value in enumerate(values):
    b.text(value + 1, i, f"{value:.2f}", va="center", fontsize=6.5, color=DARK)
b.set_xlabel("Test MAE (lakh INR)"); b.set_title("(b) Holdout MAE", fontsize=7.5, loc="left")
c = ax[2]; positions = np.arange(3); width = 0.36
c.bar(positions - width / 2, [random_cv[n] for n in models], width, color=BLUE, label="Random folds")
c.bar(positions + width / 2, [grouped_cv[n] for n in models], width, color=ORANGE, label="Locality-grouped folds")
for i, name in enumerate(models):
    c.text(positions[i] - width / 2, random_cv[name] + 0.4, f"{random_cv[name]:.1f}", ha="center", fontsize=6, color=DARK)
    c.text(positions[i] + width / 2, grouped_cv[name] + 0.4, f"{grouped_cv[name]:.1f}", ha="center", fontsize=6, color=DARK)
c.set_xticks(positions); c.set_xticklabels(["Random\nForest", "CatBoost", "XGBoost"]); c.set_ylim(0, 55)
c.set_ylabel("Pooled five-fold MAE (lakh INR)"); c.legend(frameon=False, fontsize=6, loc="upper left", handlelength=1.2)
c.set_title("(c) Cross-validation", fontsize=7.5, loc="left")
out = ROOT / "figures"; out.mkdir(exist_ok=True)
fig.savefig(out / "fig_results.pdf", bbox_inches="tight"); fig.savefig(out / "fig_results.png", dpi=200, bbox_inches="tight")
print("wrote", out / "fig_results.pdf")
print("holdout MAE", {k: round(v, 2) for k, v in holdout.items()}, "baselines", round(global_mae, 2), round(locality_mae, 2))
print("random CV", {k: round(v, 2) for k, v in random_cv.items()}, "grouped CV", {k: round(v, 2) for k, v in grouped_cv.items()})
