"""
interpret_model.py - Interpretation of the final model (XGBoost trained on V1).

1. Permutation importance on the test set: increase of the MAE (in DT) when
   one original feature is randomly shuffled. Bigger increase = more important.
2. Partial dependence: median predicted price when one feature (age, mileage,
   fiscal power) is set to a given value for all test cars, everything else
   kept as observed. Derived features (km_per_year) are recomputed coherently.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

from features import FEATURES, add_features

MODEL = Path("saved_models/XGBoost_train_v1.joblib")
SPLITS = Path("data/splits")
RESULTS = Path("reports/results")
FIG = Path("reports/figures")

model = joblib.load(MODEL)
raw = pd.read_csv(SPLITS / "test.csv")
X = add_features(raw)[FEATURES]
y = raw["price_tnd"].astype(float)

# ---------- 1. Permutation importance ----------
imp = permutation_importance(model, X, y, scoring="neg_mean_absolute_error",
                             n_repeats=20, random_state=42, n_jobs=1)
importance = pd.DataFrame({
    "feature": FEATURES,
    "MAE_increase_DT": imp.importances_mean,
    "std_DT": imp.importances_std,
}).sort_values("MAE_increase_DT", ascending=False)
importance.round(1).to_csv(RESULTS / "feature_importance.csv", index=False)

print("=== PERMUTATION IMPORTANCE (MAE increase in DT, test set) ===")
print(importance.round(0).to_string(index=False))

plt.figure(figsize=(8, 5))
plt.barh(importance["feature"], importance["MAE_increase_DT"],
         xerr=importance["std_DT"], capsize=3, color="#4C72B0")
plt.gca().invert_yaxis()
plt.xlabel("Augmentation de la MAE quand la variable est mélangée (DT)")
plt.title("Importance des variables - XGBoost (V1)")
plt.tight_layout()
plt.savefig(FIG / "09_permutation_importance.png", dpi=150)
plt.close()

# ---------- 2. Partial dependence ----------
def partial_dependence(column, grid):
    """Median predicted price when `column` is set to each grid value."""
    values = []
    for v in grid:
        d = raw.copy()
        d[column] = v
        values.append(np.median(model.predict(add_features(d)[FEATURES])))
    return np.array(values)


grids = {
    "vehicle_age": np.arange(0, 21, 1),
    "mileage_km": np.arange(0, 300_001, 20_000),
    "fiscal_power": np.arange(4, 13, 1),
}
labels = {"vehicle_age": "Âge du véhicule (années)",
          "mileage_km": "Kilométrage (km)",
          "fiscal_power": "Puissance fiscale (CV)"}

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
pdp_rows = []
for ax, (col, grid) in zip(axes, grids.items()):
    pd_values = partial_dependence(col, grid)
    ax.plot(grid, pd_values, marker="o", ms=3)
    ax.set_xlabel(labels[col])
    ax.set_ylabel("Prix médian prédit (DT)")
    ax.grid(alpha=0.3)
    pdp_rows += [{"feature": col, "value": g, "median_predicted_price": p}
                 for g, p in zip(grid, pd_values)]
plt.suptitle("Dépendance partielle - XGBoost (V1)")
plt.tight_layout()
plt.savefig(FIG / "10_partial_dependence.png", dpi=150)
plt.close()

pdp = pd.DataFrame(pdp_rows)
pdp.round(0).to_csv(RESULTS / "partial_dependence.csv", index=False)


def at(feature, value):
    row = pdp[(pdp["feature"] == feature) & (pdp["value"] == value)]
    return float(row["median_predicted_price"].iloc[0])


print("\n=== PARTIAL DEPENDENCE - KEY NUMBERS ===")
for age in [0, 3, 5, 10, 15, 20]:
    print(f"Age {age:2d} years : {at('vehicle_age', age):8.0f} DT")
print(f"-> value lost between 0 and 10 years: "
      f"{100 * (1 - at('vehicle_age', 10) / at('vehicle_age', 0)):.0f}%")
for km in [20_000, 100_000, 200_000, 300_000]:
    print(f"Mileage {km:7d} km: {at('mileage_km', km):8.0f} DT")
for cv in [4, 6, 8, 10, 12]:
    print(f"Fiscal power {cv:2d} CV: {at('fiscal_power', cv):8.0f} DT")

print("\nFigures saved: 09_permutation_importance.png, 10_partial_dependence.png")