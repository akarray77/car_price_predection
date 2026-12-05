"""
check_project.py - Final read-only check of the Tayara project.
Run from the project root:   python check_project.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "modeling"))
passed = []


def check(name, condition, detail=""):
    passed.append(bool(condition))
    status = "OK  " if condition else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))


def exists(rel):
    return (ROOT / rel).exists()


def section(title):
    print(f"\n=== {title} ===")


# ---------- 1. Scripts ----------
section("1. Scripts")
scripts = [
    "scraping/scrape_tayara_v6.py",
    "preprocessing/audit_dataset.py", "preprocessing/clean_dataset.py",
    "preprocessing/price_correction.py",
    "preprocessing/statistical_price_validation.py",
    "preprocessing/numeric_validation.py", "preprocessing/make_splits.py",
    "analysis/eda.py",
    "modeling/features.py", "modeling/torch_mlp.py", "modeling/train_ml.py",
    "modeling/train_dl.py", "modeling/compare_models.py",
    "modeling/interpret_model.py", "modeling/train_ensemble.py",
    "modeling/learning_curve.py", "app/app.py",
]
for s in scripts:
    check(s, exists(s))

# ---------- 2. Data ----------
section("2. Data")
try:
    raw = pd.read_csv(ROOT / "data/cars_dataset.csv", dtype=str)
    check("Raw dataset: 2000 rows x 15 columns", raw.shape == (2000, 15), str(raw.shape))
    check("Raw dataset: unique listing IDs", raw["listing_id"].is_unique)
except Exception as e:
    check("Raw dataset readable", False, str(e))

check("Raw backup exists", exists("data/cars_dataset_backup_2000.csv"))
check("Scraping skip log exists", exists("data/cars_dataset_skipped.csv"))

try:
    v1 = pd.read_csv(ROOT / "data/cars_clean_v1.csv")
    check("V1: 1450 rows x 16 columns", v1.shape == (1450, 16), str(v1.shape))
    check("V1: no missing price", v1["price_tnd"].notna().all())
    check("V1: prices within 3000-500000 DT",
          v1["price_tnd"].between(3000, 500000).all())
    check("V1: fiscal power <= 50 (bug fixed)",
          (v1["fiscal_power"].dropna() <= 50).all(),
          f"max = {v1['fiscal_power'].max()}")
except Exception as e:
    check("V1 readable", False, str(e))

# ---------- 3. Train / test split ----------
section("3. Train / test split")
try:
    tr1 = pd.read_csv(ROOT / "data/splits/train_v1.csv", dtype={"listing_id": str})
    tr2 = pd.read_csv(ROOT / "data/splits/train_v2.csv", dtype={"listing_id": str})
    te = pd.read_csv(ROOT / "data/splits/test.csv", dtype={"listing_id": str})
    check("Train V1: 1158 rows", len(tr1) == 1158, str(len(tr1)))
    check("Train V2: 1238 rows", len(tr2) == 1238, str(len(tr2)))
    check("Test: 292 rows", len(te) == 292, str(len(te)))
    check("No ID overlap train V1 / test",
          not set(tr1["listing_id"]) & set(te["listing_id"]))
    check("No ID overlap train V2 / test",
          not set(tr2["listing_id"]) & set(te["listing_id"]))
    check("Test contains only original prices", te["price_corrected"].eq(0).all())
    check("V2 adds exactly 80 corrected prices",
          int(tr2["price_corrected"].sum()) == 80, str(int(tr2["price_corrected"].sum())))
except Exception as e:
    check("Splits readable", False, str(e))

# ---------- 4. Models ----------
section("4. Saved models")
models = [f"{m}_{v}.joblib" for v in ("train_v1", "train_v2")
          for m in ("Ridge", "RandomForest", "XGBoost", "MLP_64_32", "MLP_128_64")]
models += ["Voting_train_v1.joblib", "Stacking_train_v1.joblib"]
for m in models:
    check(f"saved_models/{m}", exists(f"saved_models/{m}"))

try:
    import joblib
    from features import FEATURES, add_features
    final = joblib.load(ROOT / "saved_models/XGBoost_train_v1.joblib")
    test = add_features(te)
    pred = final.predict(test[FEATURES])
    mae = float(np.mean(np.abs(test["price_tnd"].astype(float) - pred)))
    check("Final model reproduces test MAE ~ 10 958 DT", abs(mae - 10958) < 5,
          f"MAE = {mae:.0f} DT")
except Exception as e:
    check("Final model loads and predicts", False, str(e))

# ---------- 5. Results and figures ----------
section("5. Results and figures")
csvs = ["ml_summary", "ml_cv_folds", "dl_summary", "dl_cv_folds", "test_metrics",
        "statistical_tests_test_set", "statistical_tests_cv", "feature_importance",
        "partial_dependence", "ensemble_summary", "learning_curve"]
for c in csvs:
    check(f"reports/results/{c}.csv", exists(f"reports/results/{c}.csv"))

figs = ["01_price_distribution", "02_numeric_distributions", "03_correlation_heatmap",
        "04_price_vs_numeric", "05_price_by_brand", "05_price_by_fuel",
        "05_price_by_transmission", "05_price_by_body_type", "05_price_by_condition",
        "05_price_by_region", "06_learning_curve_MLP_128_64_train_v1",
        "07_model_comparison_mae", "08_predicted_vs_actual",
        "09_permutation_importance", "10_partial_dependence", "11_learning_curve"]
for f in figs:
    check(f"reports/figures/{f}.png", exists(f"reports/figures/{f}.png"))

# ---------- 6. Documentation ----------
section("6. Documentation and cleanliness")
check("README.md", exists("README.md"))
check("requirements.txt", exists("requirements.txt"))
check("archive/ folder", exists("archive"))
check("Old scrapers archived",
      not exists("scraping/scrape_tayara.py") and not exists("scraping/scrape_tayara_v5.py"))

# ---------- Summary ----------
total, ok = len(passed), sum(passed)
print(f"\n{'=' * 50}\nRESULT: {ok}/{total} checks passed")
print("Project is complete and consistent." if ok == total
      else "Fix the FAIL lines above.")