# 🚗 Car Price Prediction — Tayara.tn

> End-to-end machine learning project that predicts the **asking price of used cars** listed on [Tayara.tn](https://www.tayara.tn), Tunisia's leading classifieds platform.

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-brightgreen?logo=xgboost&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-3.1-150458?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Stars](https://img.shields.io/github/stars/akarray77/car_price_predection?style=social)

---

## 📑 Table of Contents

- [📖 About the Project](#-about-the-project)
- [📊 Dataset](#-dataset)
- [🛠️ Tech Stack](#️-tech-stack)
- [📁 Project Structure](#-project-structure)
- [⚙️ Installation](#️-installation)
- [🚀 Usage](#-usage)
- [🤖 Model & Results](#-model--results)
- [📸 Screenshots](#-screenshots)
- [🔮 Future Improvements](#-future-improvements)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)
- [👤 Author](#-author)

---

## 📖 About the Project

Buying or selling a used car in Tunisia is difficult: prices are inconsistent, negotiation is opaque, and there is no reliable reference. This project builds a **data-driven price estimator** that covers the full ML pipeline:

1. **Scraping** — 2,000 listings collected from Tayara.tn with Selenium.
2. **Preprocessing** — Automated audit, conservative cleaning, and a leakage-free grouped train/test split.
3. **EDA** — Exploration of price distributions, brand effects, mileage trends, and regional patterns.
4. **Modeling** — Five algorithms compared (Ridge, Random Forest, XGBoost, and two MLP architectures), plus bonus ensemble models.
5. **Statistical validation** — Bootstrap confidence intervals, Wilcoxon signed-rank tests with Holm correction, and a corrected resampled t-test on cross-validation folds.
6. **Web app** — A Streamlit interface that predicts the price of a vehicle described by the user, shows a price band, and displays the most similar listings from the training set.

The final deployed model is **XGBoost**, which achieves a mean absolute error of **10,958 DT** on a frozen test set of 292 cars — a 54 % reduction compared to the naïve median baseline.

---

## 📊 Dataset

| Property | Value |
|---|---|
| **Source** | [Tayara.tn](https://www.tayara.tn) (scraped with Selenium) |
| **Raw listings** | ~2,000 |
| **After cleaning** | 1,450 listings |
| **Train set (V1)** | 1,158 cars |
| **Test set** | 292 cars (price-originals only, never touched during training) |
| **Columns** | 16 |

### Main Features

| Feature | Description |
|---|---|
| `brand` | Manufacturer (e.g., Toyota, Volkswagen, Mercedes-Benz) |
| `model` | Model name (target-encoded) |
| `year` | Manufacturing year (converted to `vehicle_age`) |
| `mileage_km` | Odometer reading in km |
| `fiscal_power` | Tunisian fiscal power (CV) |
| `engine_size` | Engine displacement (e.g., 1.6L) |
| `fuel` | Diesel, Essence, Hybride, etc. |
| `transmission` | Manual or Automatic |
| `body_type` | Berline, SUV, Citadine, etc. |
| `condition` | Mileage condition as stated in the listing |
| `region` | Tunisian governorate |
| `color` | Exterior colour |
| **`price_tnd`** | **Target — asking price in Tunisian Dinar** |

---

## 🛠️ Tech Stack

| Library | Version | Purpose |
|---|---|---|
| Python | 3.14 | Language |
| pandas | 3.1.0 | Data manipulation |
| numpy | 2.5.4 | Numerical computing |
| scikit-learn | 1.9.1 | ML pipelines, Ridge, Random Forest |
| XGBoost | 3.4.1 | Gradient boosting (final model) |
| PyTorch | 2.15.0 | MLP deep learning models |
| scipy | 1.18.1 | Statistical tests |
| matplotlib | 3.11.2 | Plotting |
| seaborn | 0.13.2 | Statistical visualisation |
| Streamlit | 1.67.0 | Web application |
| joblib | 1.6.0 | Model serialisation |
| Selenium | 4.50.0 | Web scraping |

---

## 📁 Project Structure

```
Tayara_Car_Price_Prediction/
├── scraping/
│   └── scrape_tayara_v6.py         # Selenium scraper (Tayara.tn)
├── preprocessing/
│   ├── audit_dataset.py            # Quality diagnostics
│   ├── clean_dataset.py            # 2 000 → 1 450 cars (conservative)
│   ├── price_correction.py         # Semi-automated price review
│   ├── statistical_price_validation.py
│   ├── numeric_validation.py
│   └── make_splits.py              # Grouped train/test split (no leakage)
├── analysis/
│   └── eda.py                      # Exploratory data analysis
├── modeling/
│   ├── features.py                 # Shared feature engineering & preprocessor
│   ├── train_ml.py                 # Ridge · Random Forest · XGBoost
│   ├── train_dl.py                 # MLP (PyTorch)
│   ├── compare_models.py           # Statistical comparison
│   ├── interpret_model.py          # Feature importance & partial dependence
│   ├── train_ensemble.py           # Voting & Stacking (bonus)
│   ├── learning_curve.py           # Data-size effect
│   └── tune_xgboost.py             # Hyperparameter search
├── app/
│   └── app.py                      # Streamlit web app
├── data/
│   ├── cars_clean.csv              # Cleaned dataset (1 450 rows, 16 cols)
│   ├── cars_clean_v1.csv           # Frozen V1 snapshot
│   ├── cars_dataset.csv            # Raw scraped data
│   └── splits/                     # train_v1, train_v2, test CSVs
├── saved_models/                   # Trained models (.joblib)
│   ├── XGBoost_train_v1.joblib     # Deployed model
│   ├── RandomForest_*.joblib
│   ├── Ridge_*.joblib
│   ├── MLP_*.joblib
│   ├── Stacking_*.joblib
│   └── Voting_*.joblib
├── reports/
│   ├── figures/                    # All EDA and model comparison plots
│   └── results/                    # CSV metrics, CV fold scores, test results
├── archive/                        # Older scripts and data snapshots
├── check_project.py                # End-to-end consistency check
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

**Prerequisites:** Python 3.14, pip, Google Chrome (for scraping only).

```bash
# 1 — Clone the repository
git clone https://github.com/akarray77/car_price_predection.git
cd car_price_predection

# 2 — Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3 — Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Run the web app

```bash
python -m streamlit run app/app.py
```

Open `http://localhost:8501` in your browser. Select the car's brand, model, year, mileage, fuel type, transmission, body type, and region — the app returns a predicted price with an indicative range and shows comparable listings.

### Reproduce the full pipeline

All commands run from the project root. Steps 1–7 have already been executed; their outputs are in `data/`.

| Step | Command | Description |
|---|---|---|
| 1 | `python scraping/scrape_tayara_v6.py --permission-confirmed` | Collect ~2,000 listings |
| 2 | `python preprocessing/audit_dataset.py` | Quality diagnostics (read-only) |
| 3 | `python preprocessing/clean_dataset.py` | Clean: 2,000 → 1,450 cars |
| 4 | `python preprocessing/price_correction.py prepare` | Semi-auto price review |
| 5 | `python preprocessing/statistical_price_validation.py` | Statistical price validation |
| 6 | `python preprocessing/numeric_validation.py` | Review missing numerics |
| 7 | `python preprocessing/make_splits.py` | Grouped, leakage-free split |
| 8 | `python analysis/eda.py` | Exploratory analysis (train only) |
| 9 | `python modeling/train_ml.py` | Ridge, Random Forest, XGBoost |
| 10 | `python modeling/train_dl.py` | MLP (PyTorch) |
| 11 | `python modeling/compare_models.py` | Metrics, bootstrap CI, Wilcoxon tests |
| 12 | `python modeling/interpret_model.py` | Feature importance, partial dependence |
| 13 | `python modeling/train_ensemble.py` | Voting & Stacking (bonus) |
| 14 | `python modeling/learning_curve.py` | Data-size learning curves |
| 15 | `python check_project.py` | Final consistency check |

---

## 🤖 Model & Results

**Test set:** 292 cars, original asking prices only.

| Model (trained on V1) | MAE (DT) | Median AE (DT) | RMSE (DT) | R² |
|---|---|---|---|---|
| Naïve baseline (median price) | 23,873 | — | — | — |
| Ridge (linear baseline) | 11,604 | 6,791 | 21,145 | 0.674 |
| Random Forest | 11,369 | 6,020 | 23,527 | 0.596 |
| **XGBoost (deployed model)** | **10,958** | **5,250** | **22,655** | **0.626** |
| MLP 64-32 (PyTorch) | 11,366 | 5,942 | 22,318 | 0.637 |
| MLP 128-64 (PyTorch) | 11,238 | 5,659 | 21,923 | 0.649 |
| Stacking (bonus) | 10,634 | 5,367 | — | 0.660 |

**Key findings:**

- XGBoost is **statistically significantly better** than the linear baseline (Wilcoxon paired test, p = 0.009 after Holm correction) and reduces error by **54 %** vs. the naïve median.
- XGBoost, Random Forest, and both MLP architectures are statistically **equivalent** at the 5 % level on this dataset size.
- **Top predictors:** vehicle age, model (target-encoded), fiscal power, and mileage.
- **Target transformation:** log(1 + price) reduces price skewness from 3.65 to −0.18.
- **No data leakage:** grouped split keeps reposts of the same car in the same fold; the preprocessor is fitted on training data only, including inside each CV fold.

---

## 📸 Screenshots

Plots are saved in `reports/figures/`. Add screenshots of the web app or key charts in the `assets/` folder and reference them here.

```
assets/
├── app_screenshot.png       # Streamlit app — price prediction form
├── price_distribution.png   # Refer to reports/figures/01_price_distribution.png
└── model_comparison.png     # Refer to reports/figures/07_model_comparison_mae.png
```

> 💡 To add screenshots: take a screenshot, save it in `assets/`, and replace the placeholder below.

| App UI | Model Comparison |
|---|---|
| *(add screenshot)* | *(add screenshot)* |

---

## 🔮 Future Improvements

1. **More data** — The learning curve shows the model still benefits from additional listings; collecting 5,000+ cars would meaningfully lower MAE.
2. **Richer features** — Trim level, options (sunroof, leather, GPS), and service history are absent from listings but strongly affect price.
3. **Deployment** — Containerise the Streamlit app with Docker and host it on a cloud platform (Render, Railway, or AWS EC2).
4. **Automated re-training** — Add a scheduled scraping job and a retraining pipeline so the model stays current as the market evolves.
5. **Price trend forecasting** — Extend the project to predict how a car's price changes over time using the `scraped_at_utc` timestamp already present in the data.

---

## 🤝 Contributing

Contributions are welcome.

```bash
# 1 — Fork the repository on GitHub
# 2 — Create a feature branch
git checkout -b feature/your-feature-name

# 3 — Commit your changes
git commit -m "feat: add your feature"

# 4 — Push to your fork
git push origin feature/your-feature-name

# 5 — Open a Pull Request on GitHub
```

Please keep commits small and descriptive.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**akarray77**
GitHub: [@akarray77](https://github.com/akarray77)

---

<p align="center">⭐ Star this repo if you found it useful</p>
