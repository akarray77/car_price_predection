"""
train_ml.py - Classical ML: Ridge (baseline), RandomForest, XGBoost.
- Target: log(1 + price); predictions are converted back to DT for all metrics.
- 5-fold GROUP cross-validation on the training set (reposts stay in one fold).
- Final evaluation on the frozen test set (original prices only).
- Fold scores are saved for the statistical comparison of models.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from features import FEATURES, add_features, build_preprocessor, group_key

SPLITS = Path("data/splits")
RESULTS = Path("reports/results")
SAVED = Path("saved_models")
RESULTS.mkdir(parents=True, exist_ok=True)
SAVED.mkdir(exist_ok=True)
SEED = 42


def make_model(regressor):
    pipe = Pipeline([("prep", build_preprocessor()), ("reg", regressor)])
    return TransformedTargetRegressor(regressor=pipe,
                                      func=np.log1p, inverse_func=np.expm1)


def get_regressors():
    regs = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
    }
    try:
        from xgboost import XGBRegressor
        regs["XGBoost"] = XGBRegressor(
            n_estimators=600, learning_rate=0.03, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1)
    except ImportError:
        print("xgboost not installed -> skipped")
    return regs


def load(name):
    df = add_features(pd.read_csv(SPLITS / f"{name}.csv"))
    return df[FEATURES], df["price_tnd"].astype(float), group_key(df)


def test_metrics(y_true, y_pred):
    return {"test_MAE": mean_absolute_error(y_true, y_pred),
            "test_RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "test_R2": r2_score(y_true, y_pred)}


X_test, y_test, _ = load("test")
cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {"MAE": "neg_mean_absolute_error",
           "RMSE": "neg_root_mean_squared_error", "R2": "r2"}
summary, folds = [], []

for version in ["train_v1", "train_v2"]:
    X_train, y_train, groups = load(version)
    for name, reg in get_regressors().items():
        model = make_model(reg)
        res = cross_validate(model, X_train, y_train, groups=groups,
                             cv=cv, scoring=scoring)
        for i in range(cv.n_splits):
            folds.append({"version": version, "model": name, "fold": i,
                          "MAE": -res["test_MAE"][i],
                          "RMSE": -res["test_RMSE"][i],
                          "R2": res["test_R2"][i]})

        model.fit(X_train, y_train)
        row = {"version": version, "model": name,
               "cv_MAE": -res["test_MAE"].mean(),
               "cv_MAE_std": res["test_MAE"].std(),
               "cv_RMSE": -res["test_RMSE"].mean(),
               "cv_R2": res["test_R2"].mean(),
               **test_metrics(y_test, model.predict(X_test))}
        summary.append(row)
        joblib.dump(model, SAVED / f"{name}_{version}.joblib")
        print(f"{version} | {name:12s} | CV MAE {row['cv_MAE']:8.0f} ± "
              f"{row['cv_MAE_std']:6.0f} | CV R2 {row['cv_R2']:.3f} | "
              f"TEST MAE {row['test_MAE']:8.0f} | TEST R2 {row['test_R2']:.3f}")

pd.DataFrame(summary).round(3).to_csv(RESULTS / "ml_summary.csv", index=False)
pd.DataFrame(folds).round(3).to_csv(RESULTS / "ml_cv_folds.csv", index=False)
print("\nSaved:", RESULTS / "ml_summary.csv", "and", RESULTS / "ml_cv_folds.csv")