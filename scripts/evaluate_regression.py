"""Regression evaluation: holdout, validation selection, median baselines, subgroup MAE, and five-fold random and locality-grouped CV.

Run from the repository root:  python scripts/evaluate_regression.py
"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]  # repository root
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error as mae, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, KFold, GroupKFold
from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from realestate.data import load_properties
from realestate.model import ModelService, FEATURES

L = 1e5
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
d = load_properties(ROOT / "data" / "properties_scraped.csv").frame
print("rows", len(d), "localities", d.locality.nunique())
print("garage unique", d.garage.unique(), "year", d.year_built.unique())
print("bhk", d.bhk.value_counts().sort_index().to_dict())
print("ptype", d.property_type.value_counts().to_dict())
print("price med/q", (d.price.quantile([.25, .5, .75]) / L).round(2).tolist(), "min/max", d.price.min() / L, d.price.max() / L)
print("area med/q", d.area_sqft.quantile([.25, .5, .75]).tolist(), "min/max", d.area_sqft.min(), d.area_sqft.max())
vc = d.locality.value_counts()
print("top5", vc.head(5).to_dict(), "top10 sum", vc.head(10).sum(), "median count", vc.median(), "max", vc.max())

x, y = d[FEATURES], d.price.astype(float)
cands = {
    "Random Forest": RandomForestRegressor(n_estimators=240, min_samples_leaf=2, max_features=0.9, random_state=42, n_jobs=-1),
    "CatBoost": CatBoostRegressor(iterations=400, depth=7, learning_rate=0.045, verbose=False, random_seed=42, allow_writing_files=False),
    "XGBoost": XGBRegressor(n_estimators=350, max_depth=6, learning_rate=0.04, subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror", random_state=42, n_jobs=-1),
}
xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.2, random_state=42)
xf, xv, yf, yv = train_test_split(xtr, ytr, test_size=0.25, random_state=43)
print("sizes", len(xtr), len(xte), len(xf), len(xv))
print("HOLDOUT / VALIDATION")
preds = {}
for n, e in cands.items():
    p = ModelService._pipeline(clone(e)).fit(xf, yf)
    v = mae(yv, p.predict(xv)) / L
    p2 = ModelService._pipeline(clone(e)).fit(xtr, ytr)
    pr = p2.predict(xte); preds[n] = pr
    print(f"{n}: val_MAE={v:.2f} test MAE={mae(yte,pr)/L:.2f} RMSE={rmse(yte,pr)/L:.2f} R2={r2_score(yte,pr):.3f}")
gm = np.full(len(yte), ytr.median())
lm = ytr.groupby(xtr.locality).median()
lp = xte.locality.map(lm).fillna(ytr.median()).values
unseen = ~xte.locality.isin(set(xtr.locality))
print("global", mae(yte, gm)/L, rmse(yte, gm)/L, r2_score(yte, gm))
print("locality", mae(yte, lp)/L, rmse(yte, lp)/L, r2_score(yte, lp))
print("unseen n", unseen.sum())
xp = preds["XGBoost"]; err = np.abs(yte.values - xp)
bins = [(0,50),(50,100),(100,200),(200,500),(500,1e9)]
for lo, hi in bins:
    m = (yte.values/L > lo) & (yte.values/L <= hi)
    print(f"bin {lo}-{hi}: n={m.sum()} MAE={err[m].mean()/L:.2f}")
print("seen", (~unseen).sum(), err[~unseen.values].mean()/L, "unseen", unseen.sum(), err[unseen.values].mean()/L)

def cv(splits, name):
    print("CV", name)
    for n in ["Global median", "Locality median"] + list(cands):
        oof = np.zeros(len(y)); fm = []
        for tr, te in splits:
            if n == "Global median": p = np.full(len(te), y.iloc[tr].median())
            elif n == "Locality median":
                m = y.iloc[tr].groupby(x.iloc[tr].locality).median()
                p = x.iloc[te].locality.map(m).fillna(y.iloc[tr].median()).values
            else:
                p = ModelService._pipeline(clone(cands[n])).fit(x.iloc[tr], y.iloc[tr]).predict(x.iloc[te])
            oof[te] = p; fm.append(mae(y.iloc[te], p) / L)
        print(f"  {n}: pooled MAE={mae(y,oof)/L:.2f} foldmean={np.mean(fm):.2f} sd={np.std(fm,ddof=1):.2f} RMSE={rmse(y,oof)/L:.2f} R2={r2_score(y,oof):.3f}")
    return
cv(list(KFold(5, shuffle=True, random_state=2026).split(x)), "random")
gs = list(GroupKFold(5).split(x, y, x.locality))
print("grouped fold test sizes", [len(t) for _, t in gs])
cv(gs, "grouped")
