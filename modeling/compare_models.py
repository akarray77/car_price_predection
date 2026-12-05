"""
compare_models.py - Validation and statistical comparison of all models.

1. Test-set metrics: MAE, RMSE, R2, MAPE, median AE + bootstrap 95% CI of MAE.
2. Wilcoxon signed-rank tests on per-car absolute errors (292 paired test cars):
   a) each V1 model vs the best V1 model
   b) V2 vs V1 for each model
   with Holm correction for multiple comparisons.
3. Corrected resampled t-test (Nadeau & Bengio, 2003) on the 5 CV fold MAEs (V1).
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import mean_squared_error, r2_score

from features import FEATURES, add_features
import torch_mlp  # noqa: F401  (needed to load the saved MLP models)

SPLITS = Path("data/splits")
RESULTS = Path("reports/results")
FIG = Path("reports/figures")
SAVED = Path("saved_models")
MODELS = ["Ridge", "RandomForest", "XGBoost", "MLP_64_32", "MLP_128_64"]
VERSIONS = ["train_v1", "train_v2"]
ALPHA = 0.05
rng = np.random.default_rng(42)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


def corrected_ttest(diff, test_train_ratio=0.25):
    """Nadeau & Bengio corrected paired t-test for k-fold CV scores."""
    k = len(diff)
    t = diff.mean() / np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    return t, 2 * stats.t.sf(abs(t), k - 1)


# ---------- 1. Test-set metrics ----------
test = add_features(pd.read_csv(SPLITS / "test.csv"))
X_test = test[FEATURES]
y_test = test["price_tnd"].astype(float).to_numpy()

preds, abs_err, rows = {}, {}, []
for version in VERSIONS:
    for name in MODELS:
        path = SAVED / f"{name}_{version}.joblib"
        if not path.exists():
            print("missing:", path)
            continue
        pred = joblib.load(path).predict(X_test)
        err = np.abs(y_test - pred)
        preds[(name, version)] = pred
        abs_err[(name, version)] = err
        boot = [err[rng.integers(0, len(err), len(err))].mean()
                for _ in range(2000)]
        rows.append({
            "model": name, "version": version,
            "MAE": err.mean(),
            "MAE_CI95_low": np.percentile(boot, 2.5),
            "MAE_CI95_high": np.percentile(boot, 97.5),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R2": r2_score(y_test, pred),
            "MAPE_%": 100 * np.mean(err / y_test),
            "MedianAE": np.median(err),
        })

metrics = pd.DataFrame(rows).sort_values("MAE")
metrics.round(3).to_csv(RESULTS / "test_metrics.csv", index=False)
print("=== TEST SET METRICS (292 cars, original prices) ===")
print(metrics.round(3).to_string(index=False))

# ---------- 2. Wilcoxon tests on per-car absolute errors ----------
v1 = metrics[metrics["version"] == "train_v1"]
best = v1.iloc[0]["model"]
tests = []

for name in MODELS:  # a) each V1 model vs the best V1 model
    if name == best or (name, "train_v1") not in abs_err:
        continue
    a, b = abs_err[(best, "train_v1")], abs_err[(name, "train_v1")]
    tests.append({"family": "models (V1)",
                  "comparison": f"{best} vs {name}",
                  "MAE_diff_A_minus_B": (a - b).mean(),
                  "p_value": stats.wilcoxon(a, b).pvalue})

for name in MODELS:  # b) V2 vs V1 for each model
    if (name, "train_v1") in abs_err and (name, "train_v2") in abs_err:
        a, b = abs_err[(name, "train_v2")], abs_err[(name, "train_v1")]
        tests.append({"family": "V2 vs V1",
                      "comparison": f"{name}: V2 vs V1",
                      "MAE_diff_A_minus_B": (a - b).mean(),
                      "p_value": stats.wilcoxon(a, b).pvalue})

tests = pd.DataFrame(tests)
tests["p_holm"] = tests.groupby("family")["p_value"].transform(
    lambda s: holm(s.to_numpy()))
tests["significant_5pct"] = tests["p_holm"] < ALPHA
tests.round(4).to_csv(RESULTS / "statistical_tests_test_set.csv", index=False)
print("\n=== WILCOXON SIGNED-RANK TESTS (negative diff = A is better) ===")
print(tests.round(4).to_string(index=False))

# ---------- 3. Corrected t-test on CV folds (V1 only) ----------
folds = pd.concat([pd.read_csv(RESULTS / "ml_cv_folds.csv"),
                   pd.read_csv(RESULTS / "dl_cv_folds.csv")])
folds = folds[folds["version"] == "train_v1"]
cv_mae = folds.pivot(index="fold", columns="model", values="MAE")
cv_best = cv_mae.mean().idxmin()

cv_rows = []
for name in cv_mae.columns:
    if name == cv_best:
        continue
    diff = (cv_mae[cv_best] - cv_mae[name]).to_numpy()
    t, p = corrected_ttest(diff)
    cv_rows.append({"comparison": f"{cv_best} vs {name}",
                    "mean_fold_MAE_diff": diff.mean(), "t": t, "p_value": p})
cv_tests = pd.DataFrame(cv_rows)
cv_tests["p_holm"] = holm(cv_tests["p_value"])
cv_tests["significant_5pct"] = cv_tests["p_holm"] < ALPHA
cv_tests.round(4).to_csv(RESULTS / "statistical_tests_cv.csv", index=False)
print("\n=== CORRECTED RESAMPLED T-TEST ON 5 CV FOLDS (V1) ===")
print(cv_tests.round(4).to_string(index=False))

# ---------- 4. Figures ----------
plot = metrics.copy()
plot["label"] = plot["model"] + " (" + plot["version"].str[-2:].str.upper() + ")"
plt.figure(figsize=(9, 5))
plt.barh(plot["label"], plot["MAE"],
         xerr=[plot["MAE"] - plot["MAE_CI95_low"],
               plot["MAE_CI95_high"] - plot["MAE"]],
         capsize=4, color=["#4C72B0" if v == "train_v1" else "#DD8452"
                           for v in plot["version"]])
plt.gca().invert_yaxis()
plt.xlabel("MAE on the test set (DT) - 95% bootstrap CI")
plt.title("Comparaison des modèles")
plt.tight_layout()
plt.savefig(FIG / "07_model_comparison_mae.png", dpi=150)
plt.close()

pred = preds[(best, "train_v1")]
plt.figure(figsize=(6, 6))
plt.scatter(y_test, pred, alpha=0.5, s=15)
lim = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
plt.plot(lim, lim, "r--", label="perfect prediction")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Prix réel (DT)")
plt.ylabel("Prix prédit (DT)")
plt.title(f"{best} (V1) - test set")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "08_predicted_vs_actual.png", dpi=150)
plt.close()
print("\nFigures saved: 07_model_comparison_mae.png, 08_predicted_vs_actual.png")