"""
train_ensemble.py - Bonus: ensemble methods (voting + stacking).

Base models: Ridge, XGBoost, MLP 128-64 (same preprocessing, log-price target).
- Voting  : simple average of the three predictions (in log space).
- Stacking: a linear meta-model with positive weights learns how to combine
            the out-of-fold predictions of the base models.
Evaluated like every other model: same GroupKFold folds on train_v1, same
frozen test set, Wilcoxon test against the final model (XGBoost V1).
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from features import FEATURES, add_features, build_preprocessor, group_key
from torch_mlp import TorchMLPRegressor

SPLITS = Path("data/splits")
RESULTS = Path("reports/results")
SAVED = Path("saved_models")
SEED = 42


def pipe(regressor):
    return Pipeline([("prep", build_preprocessor()), ("reg", regressor)])


def base_models():
    return [
        ("ridge", pipe(Ridge(alpha=1.0))),
        ("xgb", pipe(XGBRegressor(
            n_estimators=600, learning_rate=0.03, max_depth=5, subsample=0.8,
            colsample_bytree=0.8, random_state=SEED, n_jobs=-1))),
        ("mlp", pipe(TorchMLPRegressor(
            hidden_layers=(128, 64), dropout=0.2, random_state=SEED))),
    ]


def make_ensemble(kind):
    if kind == "Voting":
        ensemble = VotingRegressor(base_models())
    else:
        ensemble = StackingRegressor(
            base_models(),
            final_estimator=LinearRegression(positive=True),
            cv=KFold(n_splits=5, shuffle=True, random_state=SEED))
    return TransformedTargetRegressor(regressor=ensemble,
                                      func=np.log1p, inverse_func=np.expm1)


def load(name):
    df = add_features(pd.read_csv(SPLITS / f"{name}.csv"))
    return df[FEATURES], df["price_tnd"].astype(float), group_key(df)


def corrected_ttest(diff, test_train_ratio=0.25):
    """Nadeau & Bengio corrected paired t-test for k-fold CV scores."""
    k = len(diff)
    t = diff.mean() / np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    return t, 2 * stats.t.sf(abs(t), k - 1)


X_train, y_train, groups = load("train_v1")
X_test, y_test, _ = load("test")
y_test = y_test.to_numpy()

# Reference: the final model (XGBoost V1)
xgb_err = np.abs(y_test - joblib.load(SAVED / "XGBoost_train_v1.joblib").predict(X_test))
ml_folds = pd.read_csv(RESULTS / "ml_cv_folds.csv")
xgb_folds = (ml_folds[(ml_folds["model"] == "XGBoost")
                      & (ml_folds["version"] == "train_v1")]
             .sort_values("fold")["MAE"].to_numpy())

cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)  # same folds
scoring = {"MAE": "neg_mean_absolute_error",
           "RMSE": "neg_root_mean_squared_error", "R2": "r2"}
rng = np.random.default_rng(42)
summary, folds = [], []

for kind in ["Voting", "Stacking"]:
    print(f"\nTraining {kind} (this can take a few minutes)...")
    model = make_ensemble(kind)
    res = cross_validate(model, X_train, y_train, groups=groups,
                         cv=cv, scoring=scoring)
    fold_mae = -res["test_MAE"]
    for i in range(cv.n_splits):
        folds.append({"version": "train_v1", "model": kind, "fold": i,
                      "MAE": fold_mae[i], "RMSE": -res["test_RMSE"][i],
                      "R2": res["test_R2"][i]})

    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    err = np.abs(y_test - pred)
    boot = [err[rng.integers(0, len(err), len(err))].mean() for _ in range(2000)]
    _, cv_p = corrected_ttest(fold_mae - xgb_folds)

    row = {"model": kind,
           "cv_MAE": fold_mae.mean(), "cv_MAE_std": fold_mae.std(),
           "cv_R2": res["test_R2"].mean(),
           "test_MAE": err.mean(),
           "test_MAE_CI95": f"{np.percentile(boot, 2.5):.0f}-{np.percentile(boot, 97.5):.0f}",
           "test_RMSE": np.sqrt(mean_squared_error(y_test, pred)),
           "test_R2": r2_score(y_test, pred),
           "test_MedianAE": np.median(err),
           "diff_vs_XGBoost_DT": (err - xgb_err).mean(),
           "wilcoxon_p_vs_XGBoost": stats.wilcoxon(err, xgb_err).pvalue,
           "cv_ttest_p_vs_XGBoost": cv_p}
    summary.append(row)
    joblib.dump(model, SAVED / f"{kind}_train_v1.joblib")

    print(f"{kind}: CV MAE {row['cv_MAE']:.0f} ± {row['cv_MAE_std']:.0f} | "
          f"TEST MAE {row['test_MAE']:.0f} (CI {row['test_MAE_CI95']}) | "
          f"TEST R2 {row['test_R2']:.3f} | MedianAE {row['test_MedianAE']:.0f}")
    print(f"  vs XGBoost: {row['diff_vs_XGBoost_DT']:+.0f} DT per car | "
          f"Wilcoxon p = {row['wilcoxon_p_vs_XGBoost']:.4f} | "
          f"CV corrected t-test p = {cv_p:.4f}")

    if kind == "Stacking":
        meta = model.regressor_.final_estimator_
        weights = dict(zip(["Ridge", "XGBoost", "MLP"], meta.coef_))
        total = sum(weights.values()) or 1
        print("  Stacking weights:",
              {k: f"{v:.3f} ({100 * v / total:.0f}%)" for k, v in weights.items()},
              f"| intercept {meta.intercept_:.3f}")

pd.DataFrame(summary).round(4).to_csv(RESULTS / "ensemble_summary.csv", index=False)
pd.DataFrame(folds).round(3).to_csv(RESULTS / "ensemble_cv_folds.csv", index=False)
print("\nSaved:", RESULTS / "ensemble_summary.csv")