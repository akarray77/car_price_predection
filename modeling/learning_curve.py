"""
learning_curve.py - Would more data help?
Trains XGBoost on increasing fractions of Train V1 (5 random subsamples each)
and measures the MAE on the frozen test set. Compared with a naive baseline
that always predicts the median training price.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from features import FEATURES, add_features, build_preprocessor

SPLITS = Path("data/splits")
RESULTS = Path("reports/results")
FIG = Path("reports/figures")
FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]
N_REPEATS = 5


def make_xgb(seed):
    reg = XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=5,
                       subsample=0.8, colsample_bytree=0.8,
                       random_state=seed, n_jobs=-1)
    pipe = Pipeline([("prep", build_preprocessor()), ("reg", reg)])
    return TransformedTargetRegressor(regressor=pipe,
                                      func=np.log1p, inverse_func=np.expm1)


train = add_features(pd.read_csv(SPLITS / "train_v1.csv"))
test = add_features(pd.read_csv(SPLITS / "test.csv"))
X_test, y_test = test[FEATURES], test["price_tnd"].astype(float)

# Naive baseline: always predict the median training price
naive_mae = mean_absolute_error(
    y_test, np.full(len(y_test), train["price_tnd"].median()))
print(f"Naive baseline (median price) - test MAE: {naive_mae:.0f} DT\n")

rows = []
for frac in FRACTIONS:
    maes = []
    for seed in range(N_REPEATS if frac < 1 else 1):
        sub = train.sample(frac=frac, random_state=seed)
        model = make_xgb(seed).fit(sub[FEATURES], sub["price_tnd"].astype(float))
        maes.append(mean_absolute_error(y_test, model.predict(X_test)))
    rows.append({"fraction": frac, "n_train": int(round(frac * len(train))),
                 "test_MAE_mean": np.mean(maes), "test_MAE_std": np.std(maes)})
    print(f"{int(frac * 100):3d}% ({rows[-1]['n_train']:4d} cars): "
          f"test MAE {np.mean(maes):6.0f} ± {np.std(maes):4.0f} DT")

curve = pd.DataFrame(rows)
curve.round(1).to_csv(RESULTS / "learning_curve.csv", index=False)

plt.figure(figsize=(7, 4.5))
plt.errorbar(curve["n_train"], curve["test_MAE_mean"],
             yerr=curve["test_MAE_std"], marker="o", capsize=4,
             label="XGBoost")
plt.axhline(naive_mae, ls="--", c="grey", label="Baseline naïve (prix médian)")
plt.xlabel("Nombre d'annonces d'entraînement")
plt.ylabel("MAE sur le jeu de test (DT)")
plt.title("Courbe d'apprentissage - effet de la taille des données")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "11_learning_curve.png", dpi=150)
plt.close()

gain = curve["test_MAE_mean"].iloc[-2] - curve["test_MAE_mean"].iloc[-1]
print(f"\nGain from 80% to 100% of the data: {gain:.0f} DT")
print(f"Improvement over naive baseline: "
      f"{100 * (1 - curve['test_MAE_mean'].iloc[-1] / naive_mae):.0f}%")
print("Figure saved: 11_learning_curve.png")