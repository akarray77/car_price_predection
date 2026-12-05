import pandas as pd

# Load dataset
df = pd.read_csv("data/cars_dataset.csv")

print("=" * 60)
print("TAYARA DATASET - QUALITY AUDIT")
print("=" * 60)

# 1. Dataset information
print("\n1. DATASET SHAPE")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 2. Missing values
print("\n2. MISSING VALUES")
print(df.isnull().sum())

# 3. Duplicate advertisements
print("\n3. DUPLICATES")

print(
    "Duplicate IDs:",
    df["listing_id"].duplicated().sum()
)

features = [
    col for col in df.columns
    if col not in ["listing_id", "scraped_at_utc"]
]

print(
    "Possible duplicate cars:",
    df.duplicated(subset=features).sum()
)

# 4. Convert price for analysis
df["price"] = pd.to_numeric(
    df["price_raw_tnd"]
    .astype(str)
    .str.replace(r"\s+", "", regex=True),
    errors="coerce"
)

print("\n4. PRICE STATISTICS")
print(df["price"].describe())

# 5. Suspicious prices
suspicious_prices = df[
    (df["price"] < 3000) |
    (df["price"] > 500000) |
    (df["price"].isna())
]

print("\n5. SUSPICIOUS PRICES")
print("Total:", len(suspicious_prices))

print(
    suspicious_prices[
        ["brand", "model", "year", "price_raw_tnd"]
    ].to_string(index=False)
)

# 6. Mileage analysis
df["mileage"] = pd.to_numeric(
    df["mileage_raw"]
    .astype(str)
    .str.replace(r"\s+", "", regex=True),
    errors="coerce"
)

suspicious_mileage = df[
    (df["mileage"] < 1000) |
    (df["mileage"] > 600000) |
    (df["mileage"].isna())
]

print("\n6. SUSPICIOUS MILEAGE")
print("Total:", len(suspicious_mileage))

print(
    suspicious_mileage[
        ["brand", "model", "year", "mileage_raw"]
    ].to_string(index=False)
)

# 7. Brand distribution
print("\n7. BRAND DISTRIBUTION")
print(df["brand"].value_counts())

# 8. Fuel distribution
print("\n8. FUEL DISTRIBUTION")
print(df["fuel"].value_counts())

# 9. Transmission distribution
print("\n9. TRANSMISSION DISTRIBUTION")
print(df["transmission"].value_counts())

# 10. Region distribution
print("\n10. REGION DISTRIBUTION")
print(df["region"].value_counts())

print("\n" + "=" * 60)
print("AUDIT COMPLETED")
print("Original dataset has not been modified.")
print("=" * 60)