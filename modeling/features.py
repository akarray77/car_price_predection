"""
features.py - Feature engineering and preprocessing, shared by training and the web app.

- add_features(): row-level features computed from each car's own values (no leakage).
- build_preprocessor(): everything that LEARNS from data (medians, categories,
  target encoding, scaling). It lives in a sklearn pipeline, so it is always
  fitted on the training data only - including inside each CV fold.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.model_selection import KFold

LUXURY_BRANDS = {"Mercedes-Benz", "BMW", "Audi", "Porsche", "Land Rover",
                 "Jaguar", "Volvo", "Lexus", "Maserati"}

NUMERIC = ["vehicle_age", "mileage_km", "km_per_year", "fiscal_power", "engine_l"]
ONE_HOT = ["brand", "fuel", "transmission", "body_type", "condition", "region", "color"]
TARGET_ENC = ["model"]
BINARY = ["is_luxury"]
FEATURES = NUMERIC + ONE_HOT + TARGET_ENC + BINARY

GROUP_COLS = ["brand", "model", "year", "mileage_km",
              "region", "color", "transmission", "fuel"]


def parse_engine(value):
    """'1.6L' -> 1.6 ; '<1.0L' -> 0.9 ; '>4.0L' -> 4.5 ; unknown -> NaN."""
    if pd.isna(value):
        return np.nan
    v = str(value).strip().upper().replace("L", "")
    if v.startswith("<"):
        return 0.9
    if v.startswith(">"):
        return 4.5
    try:
        return float(v)
    except ValueError:  # 'INCONNU' and other text
        return np.nan


def add_features(df):
    """Row-level feature engineering (uses only the car's own values)."""
    out = df.copy()
    out["engine_l"] = out["engine_size"].map(parse_engine)
    out["km_per_year"] = out["mileage_km"] / out["vehicle_age"].clip(lower=1)
    out["is_luxury"] = out["brand"].isin(LUXURY_BRANDS).astype(int)
    return out


def group_key(df):
    """Same key as make_splits.py: reposts of the same car share a group."""
    cols = df[GROUP_COLS].apply(
        lambda col: col.map(lambda x: "NA" if pd.isna(x) else str(x))
    )
    return cols.agg("|".join, axis=1)


def build_preprocessor():
    numeric = Pipeline([
        # median imputation + a 0/1 column saying "this value was missing"
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    # categories seen < 10 times are grouped into one "infrequent" column
    one_hot = OneHotEncoder(handle_unknown="infrequent_if_exist",
                            min_frequency=10, sparse_output=False)
    # model -> smoothed average log-price of that model (internal cross-fitting)
    target = Pipeline([
        ("encode", TargetEncoder(target_type="continuous",
                         cv=KFold(n_splits=5, shuffle=True, random_state=42))),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", one_hot, ONE_HOT),
        ("model", target, TARGET_ENC),
        ("bin", "passthrough", BINARY),
    ])