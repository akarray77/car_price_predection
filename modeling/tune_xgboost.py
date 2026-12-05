"""
tune_xgboost.py - Hyperparameter search for the final XGBoost model (train_v1).
- Search on train_v1 only: RandomizedSearchCV, 5-fold GroupKFold (reposts grouped).
- Test set used ONCE, for the best parameters, compared with the current model.
- Writes NEW files only: saved_models/XGBoost_tuned_train_v1.joblib,
  reports/results/xgb_tuning.csv. Existing results are untouched.
Run from the project root:   python modeling/tune_xgboost.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform, wilcoxon
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from features import FEATURES, add_features, build_preprocessor, group_key

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
CURRENT = ROOT / "saved_models" / "XGBoost_train_v1.joblib"
TUNED = ROOT / "saved_models" / "XGBoost_tuned_train_v1.joblib"
OUT_CSV = ROOT / "reports" / "results" / "xgb_tuning.csv"


def make_model(regressor):  # same pipeline as train_ml.py
    pipe = Pipeline([("prep", build_preprocessor()), ("reg", regressor)])
    return TransformedTargetRegressor(regressor=pipe,
                                      func=np.log1p, inverse_func=np.expm1)


def load(name):
    df = add_features(pd.read_csv(SPLITS / f"{name}.csv"))
    return df[FEATURES], df["price_tnd"].astype(float), group_key(df)


X, y, groups = load("train_v1")
cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)

space = {
    "regressor__reg__n_estimators": randint(300, 1501),
    "regressor__reg__learning_rate": loguniform(0.01, 0.1),
    "regressor__reg__max_depth": randint(3, 9),
    "regressor__reg__min_child_weight": randint(1, 11),
    "regressor__reg__subsample": uniform(0.6, 0.4),
    "regressor__reg__colsample_bytree": uniform(0.5, 0.5),
    "regressor__reg__reg_lambda": loguniform(0.1, 10),
}
search = RandomizedSearchCV(
    make_model(XGBRegressor(random_state=SEED, n_jobs=-1)), space, n_iter=30,
    scoring="neg_mean_absolute_error", cv=cv, random_state=SEED, n_jobs=1,
    refit=True)
search.fit(X, y, groups=groups)

res = pd.DataFrame(search.cv_results_)
cols = [c for c in res if c.startswith("param_")] + ["mean_test_score",
                                                     "std_test_score", "rank_test_score"]
res = res[cols].rename(columns=lambda c: c.replace("param_regressor__reg__", ""))
res["cv_MAE"] = -res.pop("mean_test_score")
res["cv_MAE_std"] = res.pop("std_test_score")
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
res.sort_values("rank_test_score").to_csv(OUT_CSV, index=False)

best = search.best_estimator_
joblib.dump(best, TUNED)

# Current model, same CV splits (unfitted clone of its configuration)
current = joblib.load(CURRENT)
cur_cv = -cross_val_score(make_model(XGBRegressor(
    n_estimators=600, learning_rate=0.03, max_depth=5, subsample=0.8,
    colsample_bytree=0.8, random_state=SEED, n_jobs=-1)),
    X, y, groups=groups, cv=cv, scoring="neg_mean_absolute_error")
best_i = search.best_index_
tun_mean = -search.cv_results_["mean_test_score"][best_i]
tun_std = search.cv_results_["std_test_score"][best_i]

# Test set: evaluated once, best parameters only
Xt, yt, _ = load("test")
p_cur, p_tun = current.predict(Xt), best.predict(Xt)
e_cur, e_tun = np.abs(yt - p_cur), np.abs(yt - p_tun)

print("Best params:")
for k, v in search.best_params_.items():
    print(f"  {k.replace('regressor__reg__', '')}: {v:.4g}")
print(f"CV MAE  current: {cur_cv.mean():,.0f} ± {cur_cv.std():,.0f} DT")
print(f"CV MAE  tuned  : {tun_mean:,.0f} ± {tun_std:,.0f} DT")
for name, p in (("current", p_cur), ("tuned", p_tun)):
    print(f"Test {name:7s}: MAE {mean_absolute_error(yt, p):,.0f} | "
          f"MedianAE {median_absolute_error(yt, p):,.0f} | R2 {r2_score(yt, p):.3f}")
print(f"Wilcoxon (paired abs. errors, n={len(yt)}): "
      f"p = {wilcoxon(e_cur, e_tun).pvalue:.4f}")
print(f"Saved: {TUNED.name}, {OUT_CSV.name}")
