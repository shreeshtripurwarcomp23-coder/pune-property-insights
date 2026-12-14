"""Extended comparison: seven regressors (holdout + five-fold CV), permutation importance,
per-class metrics of the price-band classifier, residual statistics, and dataset figures.

Run from the repository root:  python scripts/evaluate_extended.py
Writes figures/fig_extended.pdf (requires matplotlib).
"""
import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error as mae, mean_squared_error, r2_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split, KFold, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from realestate.classifier import PriceBandService, price_band
from realestate.data import load_properties
from realestate.model import ModelService, FEATURES

L = 1e5
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
d = load_properties(ROOT / "data" / "properties_scraped.csv").frame
x, y = d[FEATURES], d.price.astype(float)
xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.2, random_state=42)
xf, xv, yf, yv = train_test_split(xtr, ytr, test_size=0.25, random_state=43)

regs = {
    "Ridge": Ridge(alpha=1.0),
    "KNN": KNeighborsRegressor(n_neighbors=5),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=240, min_samples_leaf=2, max_features=0.9, random_state=42, n_jobs=-1),
    "CatBoost": CatBoostRegressor(iterations=400, depth=7, learning_rate=0.045, verbose=False, random_seed=42, allow_writing_files=False),
    "XGBoost": XGBRegressor(n_estimators=350, max_depth=6, learning_rate=0.04, subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror", random_state=42, n_jobs=-1),
}
out = {"holdout": {}, "cv_random": {}, "cv_grouped": {}}
fitted, preds = {}, {}
print("HOLDOUT (155 test records)")
for n, e in regs.items():
    v = mae(yv, ModelService._pipeline(clone(e)).fit(xf, yf).predict(xv)) / L
    m = ModelService._pipeline(clone(e)).fit(xtr, ytr); fitted[n] = m
    p = m.predict(xte); preds[n] = p
    out["holdout"][n] = dict(val_mae=v, mae=mae(yte, p) / L, rmse=rmse(yte, p) / L, r2=r2_score(yte, p))
    print(f"{n}: val={v:.2f} MAE={out['holdout'][n]['mae']:.2f} RMSE={out['holdout'][n]['rmse']:.2f} R2={out['holdout'][n]['r2']:.3f}")

def cv(splits, key):
    print("FIVE-FOLD", key)
    for n, e in regs.items():
        oof = np.zeros(len(y)); fm = []
        for tr, te in splits:
            p = ModelService._pipeline(clone(e)).fit(x.iloc[tr], y.iloc[tr]).predict(x.iloc[te])
            oof[te] = p; fm.append(mae(y.iloc[te], p) / L)
        out[key][n] = dict(mae=mae(y, oof) / L, fold_mean=float(np.mean(fm)), fold_sd=float(np.std(fm, ddof=1)), rmse=rmse(y, oof) / L, r2=r2_score(y, oof))
        r = out[key][n]
        print(f"  {n}: MAE={r['mae']:.2f} fold={r['fold_mean']:.2f}+-{r['fold_sd']:.2f} RMSE={r['rmse']:.2f} R2={r['r2']:.3f}")
cv(list(KFold(5, shuffle=True, random_state=2026).split(x)), "cv_random")
cv(list(GroupKFold(5).split(x, y, x.locality)), "cv_grouped")

print("PERMUTATION IMPORTANCE (CatBoost, test MAE increase in lakh INR, 20 repeats, seed 42)")
pi = permutation_importance(fitted["CatBoost"], xte, yte, scoring="neg_mean_absolute_error", n_repeats=20, random_state=42)
imp = {f: (float(m) / L, float(s) / L) for f, m, s in zip(FEATURES, pi.importances_mean, pi.importances_std) }
for f, (m, s) in sorted(imp.items(), key=lambda t: -t[1][0]): print(f"  {f}: {m:.2f} +- {s:.2f}")
out["perm_importance"] = imp

print("RESIDUALS (CatBoost, test)")
res = (yte.values - preds["CatBoost"]) / L
print(f"  mean={res.mean():.2f} sd={res.std(ddof=1):.2f} median={np.median(res):.2f} p5={np.percentile(res,5):.2f} p95={np.percentile(res,95):.2f}")
rel = np.abs(res) / (yte.values / L)
print(f"  median abs % error={np.median(rel)*100:.1f}  within 20%={np.mean(rel<=0.2)*100:.1f}%  within 10%={np.mean(rel<=0.1)*100:.1f}%")
out["residuals"] = dict(mean=float(res.mean()), sd=float(res.std(ddof=1)), median_ape=float(np.median(rel)), within20=float(np.mean(rel <= .2)), within10=float(np.mean(rel <= .1)))

print("PER-CLASS METRICS (selected price-band classifier, test set)")
svc = PriceBandService(ROOT / "data" / "properties_scraped.csv")
name = svc.metrics()["selected"]; print(" selected:", name)
sel = dict(svc._candidates())
band = lambda s: price_band(s.values)
est = ModelService._pipeline(clone(sel[name])).fit(xtr, band(ytr))
cp = np.asarray(est.predict(xte)).ravel().astype(int)
pr, rc, f1, sup = precision_recall_fscore_support(band(yte), cp, zero_division=0)
for i, b in enumerate(["Budget", "Mid", "Premium"]):
    print(f"  {b}: P={pr[i]:.3f} R={rc[i]:.3f} F1={f1[i]:.3f} support={sup[i]}")
out["per_class"] = dict(model=name, precision=pr.tolist(), recall=rc.tolist(), f1=f1.tolist(), support=sup.tolist())
json.dump(out, open(ROOT / "figures" / "extended_results.json", "w"), indent=1)

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib not installed; skipping figures")
plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
order = sorted(imp, key=lambda f: imp[f][0])
ax[0].barh(order, [imp[f][0] for f in order], xerr=[imp[f][1] for f in order], color="#2a6fb0", error_kw={"lw": .8})
ax[0].set_xlabel("MAE increase (lakh INR)"); ax[0].set_title("(a) Permutation importance", fontsize=8)
shown = res[np.abs(res) <= 300]; print("  residuals within +-300 lakh:", len(shown), "of", len(res))
ax[1].hist(shown, bins=30, color="#2a6fb0"); ax[1].axvline(0, color="k", lw=.8)
ax[1].set_xlabel("Residual, |r| \u2264 300 (lakh INR)"); ax[1].set_ylabel("Records"); ax[1].set_title("(b) CatBoost residuals", fontsize=8)
names = list(regs); r2 = [out["holdout"][n]["r2"] for n in names]
ax[2].barh(names, r2, color=["#9aa5b1"] * 4 + ["#2a6fb0"] * 3); ax[2].set_xlim(0.4, 0.75)
ax[2].set_xlabel("Test $R^2$"); ax[2].set_title("(c) Seven regressors", fontsize=8)
for a in ax:
    for s in ("top", "right"): a.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(ROOT / "figures" / "fig_extended.pdf")

print("figures written")
