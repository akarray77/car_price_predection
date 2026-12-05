import pandas as pd
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT = Path("data/cars_dataset.csv")
OUTPUT = Path("data/cars_clean.csv")
REVIEW = Path("data/cars_quality_review.csv")

MIN_PRICE = 3000
MAX_PRICE = 500000

MIN_MILEAGE = 1000
MAX_MILEAGE = 600000

MIN_YEAR = 1950

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(INPUT, dtype="string")

initial_count = len(df)

print("=" * 60)
print("TAYARA - DATA PREPROCESSING")
print("=" * 60)

print("\nInitial shape:", df.shape)

# Keep a copy of original data
raw = df.copy()

# ==========================================
# 3. CLEAN TEXT VALUES
# ==========================================

for col in df.columns:
    df[col] = df[col].str.strip()
    df[col] = df[col].replace("", pd.NA)

# ==========================================
# 4. DETECT DUPLICATES
# ==========================================

features = [
    col for col in df.columns
    if col not in ["listing_id", "scraped_at_utc"]
]

duplicate_ids = df["listing_id"].duplicated()

duplicate_cars = df.duplicated(
    subset=features
)

duplicate_mask = duplicate_ids | duplicate_cars

print("\nDuplicate rows:", duplicate_mask.sum())

# ==========================================
# 5. NUMERICAL CONVERSION
# ==========================================

def convert_numeric(series):

    return pd.to_numeric(
        series.str.replace(r"\s+", "", regex=True),
        errors="coerce"
    )


df["price_tnd"] = convert_numeric(
    df["price_raw_tnd"]
)

df["mileage_km"] = convert_numeric(
    df["mileage_raw"]
)

df["year"] = convert_numeric(
    df["year"]
)

df["fiscal_power"] = convert_numeric(
    df["fiscal_power"]
)

# ==========================================
# 6. CLEAN PRICE
# ==========================================

valid_price = df["price_tnd"].between(
    MIN_PRICE,
    MAX_PRICE
).fillna(False)

invalid_price = ~valid_price

print("\nSuspicious prices:", invalid_price.sum())

# ==========================================
# 7. CLEAN MILEAGE
# ==========================================

valid_mileage = df["mileage_km"].between(
    MIN_MILEAGE,
    MAX_MILEAGE
).fillna(False)

# Zero mileage can be valid for a new car
new_vehicle = (
    df["condition"]
    .str.casefold()
    .eq("nouveau")
    .fillna(False)
)

valid_zero = (
    df["mileage_km"].eq(0).fillna(False)
    & new_vehicle
)

valid_mileage = valid_mileage | valid_zero

invalid_mileage = ~valid_mileage

print(
    "Suspicious mileage:",
    invalid_mileage.sum()
)

df.loc[
    invalid_mileage,
    "mileage_km"
] = pd.NA

# ==========================================
# 8. CLEAN YEAR
# ==========================================

scraped_dates = pd.to_datetime(
    df["scraped_at_utc"],
    errors="coerce",
    utc=True
)

reference_year = scraped_dates.dt.year

valid_year = (
    df["year"].ge(MIN_YEAR)
    & df["year"].le(reference_year)
    & df["year"].mod(1).eq(0)
).fillna(False)

invalid_year = ~valid_year

print("Invalid or missing years:", invalid_year.sum())

df.loc[invalid_year, "year"] = pd.NA

# ==========================================
# 9. CLEAN FISCAL POWER
# ==========================================

MAX_FISCAL_POWER = 50

valid_power = (
    df["fiscal_power"].between(1, MAX_FISCAL_POWER)
    & df["fiscal_power"].mod(1).eq(0)
).fillna(False)

df.loc[
    ~valid_power,
    "fiscal_power"
] = pd.NA

# ==========================================
# 10. CATEGORICAL VARIABLES
# ==========================================

categorical_columns = [
    "region",
    "color",
    "condition",
    "transmission",
    "engine_size",
    "brand",
    "model",
    "body_type",
    "fuel"
]

for col in categorical_columns:

    df[col] = (
        df[col]
        .str.replace(r"\s+", " ", regex=True)
        .fillna("Inconnu")
    )

# ==========================================
# 11. FEATURE ENGINEERING
# ==========================================

# Age of the vehicle when the ad was collected

df["vehicle_age"] = reference_year - df["year"]

# ==========================================
# 12. SAVE SUSPICIOUS RECORDS
# ==========================================

review = raw.copy()

review["duplicate"] = duplicate_mask
review["invalid_price"] = invalid_price
review["invalid_mileage"] = invalid_mileage
review["invalid_year"] = invalid_year
review["invalid_fiscal_power"] = ~valid_power

review_mask = (
    duplicate_mask
    | invalid_price
    | invalid_mileage
    | invalid_year
    | ~valid_power
)

review.loc[review_mask].to_csv(
    REVIEW,
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 13. REMOVE INVALID TARGETS AND DUPLICATES
# ==========================================
# Save non-duplicate rows excluded only because of their price.
# They are NOT part of V1; they are only used for the V2 experiment.
excluded = df.loc[~duplicate_mask & invalid_price].drop(
    columns=["price_raw_tnd", "mileage_raw"]
)
excluded.to_csv(
    "data/cars_excluded_price.csv",
    index=False,
    encoding="utf-8-sig"
)

df = df.loc[
    ~duplicate_mask & valid_price
].copy()

# Remove redundant raw columns

df = df.drop(
    columns=[
        "price_raw_tnd",
        "mileage_raw"
    ]
)

# Reset index

df = df.reset_index(drop=True)

# ==========================================
# 14. SAVE CLEAN DATASET
# ==========================================

df.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 15. FINAL REPORT
# ==========================================

print("\n" + "=" * 60)
print("FINAL CLEANING REPORT")
print("=" * 60)

print("Original rows:", initial_count)
print("Clean rows:", len(df))
print("Removed rows:", initial_count - len(df))

print("\nFinal dataset shape:", df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nClean price statistics:")
print(df["price_tnd"].describe())

print("\nDataset preview:")

print(
    df[
        [
            "brand",
            "model",
            "year",
            "vehicle_age",
            "mileage_km",
            "price_tnd"
        ]
    ].head(10).to_string(index=False)
)

print("\nClean dataset:", OUTPUT)
print("Records requiring review:", REVIEW)
print("Original dataset preserved:", INPUT)

print("=" * 60)
print("PREPROCESSING COMPLETED")
print("=" * 60)