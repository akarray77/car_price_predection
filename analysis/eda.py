"""
eda.py - Exploratory Data Analysis on the TRAINING set only (train_v1).
The test set is never inspected, so it cannot bias our modelling choices.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures to files, no windows
import matplotlib.pyplot as plt
import seaborn as sns

TRAIN = Path("data/splits/train_v1.csv")
FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(TRAIN)

# Row-level features (no statistics learned -> no leakage)
df["log_price"] = np.log1p(df["price_tnd"])
df["km_per_year"] = df["mileage_km"] / df["vehicle_age"].clip(lower=1)


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close()
    print("saved", name)


# ---------- 1. Target distribution ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(df["price_tnd"], bins=50, ax=ax[0])
ax[0].set_title("Prix (DT)")
sns.histplot(df["log_price"], bins=50, ax=ax[1])
ax[1].set_title("log(1 + prix)")
save("01_price_distribution.png")
print("Skewness price:", round(df["price_tnd"].skew(), 2),
      "| log price:", round(df["log_price"].skew(), 2))

# ---------- 2. Numeric distributions + boxplots ----------
num = ["mileage_km", "year", "vehicle_age", "fiscal_power", "km_per_year"]
fig, axes = plt.subplots(2, len(num), figsize=(18, 7))
for i, c in enumerate(num):
    sns.histplot(df[c].dropna(), bins=40, ax=axes[0, i])
    axes[0, i].set_title(c)
    sns.boxplot(x=df[c].dropna(), ax=axes[1, i])
save("02_numeric_distributions.png")

# ---------- 3. Correlation heatmap ----------
corr = df[num + ["price_tnd", "log_price"]].corr(method="spearman")
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Matrice de corrélation (Spearman)")
save("03_correlation_heatmap.png")
print("\nCorrelation with log_price:")
print(corr["log_price"].sort_values().round(2))

# ---------- 4. Price vs numeric features ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, c in zip(axes, ["vehicle_age", "mileage_km", "fiscal_power"]):
    sns.scatterplot(data=df, x=c, y="price_tnd", alpha=0.4, s=15, ax=ax)
    ax.set_yscale("log")
    ax.set_title(f"Prix vs {c}")
save("04_price_vs_numeric.png")

# ---------- 5. Price by categorical feature ----------
for c in ["brand", "fuel", "transmission", "body_type", "condition", "region"]:
    top = df[c].value_counts().head(12).index
    sub = df[df[c].isin(top)]
    order = sub.groupby(c)["price_tnd"].median().sort_values(ascending=False).index
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=sub, x=c, y="price_tnd", order=order)
    plt.yscale("log")
    plt.xticks(rotation=45, ha="right")
    plt.title(f"Prix par {c} (12 plus fréquents)")
    save(f"05_price_by_{c}.png")

# ---------- 6. Categorical cardinality ----------
cats = ["brand", "model", "region", "fuel", "transmission",
        "body_type", "condition", "color", "engine_size"]
print("\nNumber of distinct values:")
print(df[cats].nunique())
print("\nModels seen fewer than 5 times:",
      int((df["model"].value_counts() < 5).sum()))
print("\nengine_size values:")
print(df["engine_size"].value_counts().head(20))