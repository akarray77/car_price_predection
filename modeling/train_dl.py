"""
train_dl.py - Deep learning: dense neural network (MLP) in PyTorch.
Same preprocessing, same target (log price), same GroupKFold folds and the
same frozen test set as train_ml.py, so the ML vs DL comparison is fair.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from features import FEATURES, add_features, build_preprocessor, group_key
from torch_mlp import TorchMLPRegressor

SPLITS = Path("data/splits")
RESULTS = Path("reports/results")
FIG = Path("reports/figures")
SAVED = Path("saved_models")
for p in (RESULTS, FIG, SAVED):
    p.mkdir(parents=True, exist_ok=True)
SEED = 42

CONFIGS = {
    "MLP_64_32": dict(hidden_layers=(64, 32), dropout=0.1),
    "MLP_128_64": dict(hidden_layers=(128, 64), dropout=0.2),
}


def make_model(regressor):
    pipe = Pipeline([("prep", build_preprocessor()), ("reg", regressor)])
    return TransformedTargetRegressor(regressor=pipe,
                                      func=np.log1p, inverse_func=np.expm1)


def load(name):
    df = add_features(pd.read_csv(SPLITS / f"{name}.csv"))
    return df[FEATURES], df["price_tnd"].astype(float), group_key(df)


def plot_learning_curve(mlp, title, path):
    plt.figure(figsize=(7, 4))
    plt.plot(mlp.history_["train_loss"], label="train")
    plt.plot(mlp.history_["val_loss"], label="validation")
    plt.axvline(mlp.best_epoch_ - 1, ls="--", c="grey",
                label=f"best epoch = {mlp.best_epoch_}")
    plt.xlabel("Epoch")
    plt.ylabel("MSE (standardised log price)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


X_test, y_test, _ = load("test")
cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)  # same folds as ML
scoring = {"MAE": "neg_mean_absolute_error",
           "RMSE": "neg_root_mean_squared_error", "R2": "r2"}
summary, folds = [], []

for version in ["train_v1", "train_v2"]:
    X_train, y_train, groups = load(version)
    for name, params in CONFIGS.items():
        model = make_model(TorchMLPRegressor(random_state=SEED, **params))
        res = cross_validate(model, X_train, y_train, groups=groups,
                             cv=cv, scoring=scoring)
        for i in range(cv.n_splits):
            folds.append({"version": version, "model": name, "fold": i,
                          "MAE": -res["test_MAE"][i],
                          "RMSE": -res["test_RMSE"][i],
                          "R2": res["test_R2"][i]})

        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mlp = model.regressor_.named_steps["reg"]
        plot_learning_curve(mlp, f"{name} - {version}",
                            FIG / f"06_learning_curve_{name}_{version}.png")

        row = {"version": version, "model": name,
               "cv_MAE": -res["test_MAE"].mean(),
               "cv_MAE_std": res["test_MAE"].std(),
               "cv_RMSE": -res["test_RMSE"].mean(),
               "cv_R2": res["test_R2"].mean(),
               "test_MAE": mean_absolute_error(y_test, pred),
               "test_RMSE": np.sqrt(mean_squared_error(y_test, pred)),
               "test_R2": r2_score(y_test, pred),
               "best_epoch": mlp.best_epoch_}
        summary.append(row)
        joblib.dump(model, SAVED / f"{name}_{version}.joblib")
        print(f"{version} | {name:10s} | CV MAE {row['cv_MAE']:8.0f} ± "
              f"{row['cv_MAE_std']:6.0f} | CV R2 {row['cv_R2']:.3f} | "
              f"TEST MAE {row['test_MAE']:8.0f} | TEST R2 {row['test_R2']:.3f} | "
              f"best epoch {mlp.best_epoch_}")

pd.DataFrame(summary).round(3).to_csv(RESULTS / "dl_summary.csv", index=False)
pd.DataFrame(folds).round(3).to_csv(RESULTS / "dl_cv_folds.csv", index=False)
print("\nSaved:", RESULTS / "dl_summary.csv", "and", RESULTS / "dl_cv_folds.csv")