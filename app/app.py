"""
app.py - Streamlit web app: estimate the asking price of a used car (Tayara.tn).
Run from the project root:   python -m streamlit run app/app.py
"""
import sys
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "modeling"))  # shared preprocessing (features.py)
from features import FEATURES, add_features  # noqa: E402

MODEL_PATH = ROOT / "saved_models" / "XGBoost_train_v1.joblib"
TRAIN_PATH = ROOT / "data" / "splits" / "train_v1.csv"
TEST_PATH = ROOT / "data" / "splits" / "test.csv"
METRICS_PATH = ROOT / "reports" / "results" / "test_metrics.csv"
REF_YEAR = 2026  # scraping year: vehicle_age = REF_YEAR - year (as in training)
YEAR_WINDOW = 2  # comparable listings: same brand + model, year +/- 2
MAX_CARDS = 6    # comparable listings shown as cards

st.set_page_config(page_title="Tayara Car Price Predictor", page_icon="🚗",
                   layout="wide")


# ---------------- Loading (cached) ----------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_train():
    return pd.read_csv(TRAIN_PATH)


@st.cache_data
def error_band():
    """80% empirical band from the test set: real price / predicted price."""
    test = pd.read_csv(TEST_PATH)
    pred = load_model().predict(add_features(test)[FEATURES])
    ratio = test["price_tnd"].astype(float) / pred
    return float(np.percentile(ratio, 10)), float(np.percentile(ratio, 90))


@st.cache_data
def final_metrics():
    """Test metrics of the final model, read from the results file.
    Fallback (file missing): the MAE and median error cited in the report."""
    try:
        m = pd.read_csv(METRICS_PATH)
        row = m[(m["model"] == "XGBoost") & (m["version"] == "train_v1")].iloc[0]
        return {k: float(row[k]) for k in
                ("MAE", "MedianAE", "RMSE", "R2", "MAPE_%") if k in row.index}
    except (OSError, KeyError, IndexError):
        return {"MAE": 10958.0, "MedianAE": 5250.0}


def fmt(x):
    """Format a price the French way: 54 471 DT."""
    return f"{x:,.0f} DT".replace(",", " ")


model = load_model()
train = load_train()


def options(col):
    return sorted(train[col].dropna().astype(str).unique())


# ---------------- Style ----------------
st.markdown("""
<style>
:root {
  --ink: #0f172a; --muted: #64748b; --line: #e2e8f0;
  --accent: #2563eb; --accent-soft: #eff6ff; --ok: #16a34a;
}
html, body, [class*="css"] {
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}
.block-container { max-width: 1200px; padding-top: 2rem; padding-bottom: 2rem; }
#MainMenu, footer { visibility: hidden; }

/* Hero */
.hero {
  background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
  color: #fff; border-radius: 18px; padding: 28px 32px; margin-bottom: 1.5rem;
  display: flex; justify-content: space-between; align-items: center;
  flex-wrap: wrap; gap: 16px; box-shadow: 0 10px 30px rgba(15,23,42,.18);
}
.hero h1 { color: #fff; font-size: 1.9rem; font-weight: 700; margin: 0;
           padding: 0; letter-spacing: -.02em; }
.hero p { color: #cbd5e1; margin: 6px 0 0; font-size: 1rem; }
.status {
  display: inline-flex; align-items: center; gap: 8px; white-space: nowrap;
  background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.18);
  padding: 6px 14px; border-radius: 999px; font-size: .85rem; color: #e2e8f0;
}
.status .dot { width: 8px; height: 8px; border-radius: 50%; background: #22c55e;
               box-shadow: 0 0 0 3px rgba(34,197,94,.25); }

/* Section titles */
.section-title { font-size: .78rem; font-weight: 700; letter-spacing: .08em;
                 text-transform: uppercase; color: var(--accent);
                 margin: 0 0 .4rem; }
.section-head { font-size: 1.25rem; font-weight: 700; color: var(--ink);
                margin: 2rem 0 .2rem; letter-spacing: -.01em; }
.section-sub { color: var(--muted); font-size: .92rem; margin-bottom: 1rem; }

/* Bordered containers -> cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: #fff; border-radius: 14px !important;
  border: 1px solid var(--line) !important;
  box-shadow: 0 1px 3px rgba(15,23,42,.05);
}

/* Primary button */
div.stButton > button[kind="primary"] {
  width: 100%; height: 3rem; border-radius: 10px; font-weight: 600;
  font-size: 1rem; box-shadow: 0 4px 14px rgba(37,99,235,.3);
}

/* Result card */
.result { text-align: center; padding: 8px 4px 4px; }
.result .label { color: var(--muted); font-size: .85rem; font-weight: 600;
                 text-transform: uppercase; letter-spacing: .06em; }
.result .price { font-size: 2.8rem; font-weight: 800; color: var(--ink);
                 letter-spacing: -.03em; line-height: 1.15; margin: 6px 0 2px; }
.range { margin: 22px 0 8px; }
.range .bar { position: relative; height: 8px; border-radius: 999px;
              background: linear-gradient(90deg, #bfdbfe, #2563eb, #bfdbfe); }
.range .marker { position: absolute; top: 50%; width: 18px; height: 18px;
                 border-radius: 50%; background: #fff; border: 4px solid var(--ink);
                 transform: translate(-50%, -50%); }
.range .ends { display: flex; justify-content: space-between; margin-top: 10px;
               font-size: .85rem; color: var(--muted); }
.range .ends b { display: block; color: var(--ink); font-size: 1rem; }
.note { background: var(--accent-soft); color: #1e3a8a; border-radius: 10px;
        padding: 10px 14px; font-size: .85rem; margin-top: 14px; text-align: left; }
.placeholder { color: var(--muted); text-align: center; padding: 48px 12px; }
.placeholder .big { font-size: 2.2rem; color: #cbd5e1; font-weight: 800; }

/* Listing cards */
.lcard { background: #fff; border: 1px solid var(--line); border-radius: 14px;
         padding: 16px 18px; margin-bottom: 14px;
         box-shadow: 0 1px 3px rgba(15,23,42,.05); }
.lcard .top { display: flex; justify-content: space-between; align-items: baseline;
              gap: 8px; }
.lcard .name { font-weight: 700; color: var(--ink); }
.lcard .lprice { font-weight: 800; color: var(--accent); white-space: nowrap; }
.lcard .meta { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.chip { background: #f1f5f9; color: #334155; border-radius: 999px;
        padding: 3px 10px; font-size: .78rem; }
.lcard .ref { color: #94a3b8; font-size: .75rem; margin-top: 10px; }

/* Metric cards */
.mcard { background: #fff; border: 1px solid var(--line); border-radius: 14px;
         padding: 16px 18px; height: 100%;
         box-shadow: 0 1px 3px rgba(15,23,42,.05); }
.mcard .k { color: var(--muted); font-size: .78rem; font-weight: 600;
            text-transform: uppercase; letter-spacing: .05em; }
.mcard .v { color: var(--ink); font-size: 1.55rem; font-weight: 800;
            margin: 4px 0 2px; letter-spacing: -.02em; }
.mcard .d { color: var(--muted); font-size: .8rem; }

.app-footer { text-align: center; color: #94a3b8; font-size: .8rem;
              border-top: 1px solid var(--line); margin-top: 2.5rem;
              padding-top: 1rem; }
</style>
""", unsafe_allow_html=True)


def chip(text):
    return f'<span class="chip">{escape(str(text))}</span>'


def listing_card(r):
    """Card for one real listing of the training data (missing values skipped)."""
    chips = [chip(int(r["year"]))] if pd.notna(r.get("year")) else []
    if pd.notna(r.get("mileage_km")):
        chips.append(chip(f"{r['mileage_km']:,.0f} km".replace(",", " ")))
    if pd.notna(r.get("fiscal_power")):
        chips.append(chip(f"{r['fiscal_power']:.0f} CV"))
    for col in ("fuel", "transmission", "condition"):
        if pd.notna(r.get(col)):
            chips.append(chip(r[col]))
    if pd.notna(r.get("region")):
        chips.append(chip(str(r["region"]).title()))
    ref = (f'<div class="ref">Annonce n° {escape(str(r["listing_id"]))}</div>'
           if pd.notna(r.get("listing_id")) else "")
    return (f'<div class="lcard"><div class="top">'
            f'<span class="name">{escape(str(r["brand"]))} {escape(str(r["model"]))}</span>'
            f'<span class="lprice">{fmt(r["price_tnd"])}</span></div>'
            f'<div class="meta">{"".join(chips)}</div>{ref}</div>')


def metric_card(label, value, desc):
    return (f'<div class="mcard"><div class="k">{label}</div>'
            f'<div class="v">{value}</div><div class="d">{desc}</div></div>')


# ---------------- Header ----------------
st.markdown("""
<div class="hero">
  <div>
    <h1>Tayara Car Price Predictor</h1>
    <p>Estimation intelligente du prix d'annonce des voitures d'occasion en Tunisie.</p>
  </div>
  <span class="status"><span class="dot"></span>Modèle prêt · XGBoost</span>
</div>
""", unsafe_allow_html=True)

form_col, result_col = st.columns([3, 2], gap="large")

# ---------------- Inputs ----------------
with form_col:
    with st.container(border=True):
        st.markdown('<div class="section-title">Informations du véhicule</div>',
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            brand = st.selectbox("Marque", options("brand"))
        with b:
            brand_models = sorted(train.loc[train["brand"] == brand, "model"]
                                  .astype(str).unique())
            model_name = st.selectbox("Modèle", brand_models)
        a, b = st.columns(2)
        with a:
            year = st.number_input("Année", min_value=1990, max_value=REF_YEAR,
                                   value=2018)
        with b:
            mileage_unknown = st.checkbox("Kilométrage inconnu")
            mileage = None if mileage_unknown else st.number_input(
                "Kilométrage (km)", min_value=0, max_value=600_000,
                value=100_000, step=5_000)

    with st.container(border=True):
        st.markdown('<div class="section-title">Caractéristiques techniques</div>',
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            fuel = st.selectbox("Carburant", options("fuel"))
        with b:
            transmission = st.selectbox("Boîte de vitesses", options("transmission"))
        a, b = st.columns(2)
        with a:
            power_unknown = st.checkbox("Puissance fiscale inconnue")
            power = None if power_unknown else st.number_input(
                "Puissance fiscale (CV)", min_value=1, max_value=50, value=6)
        with b:
            engine_size = st.selectbox("Cylindrée", options("engine_size"))
        body_type = st.selectbox("Carrosserie", options("body_type"))

    with st.container(border=True):
        st.markdown('<div class="section-title">Informations complémentaires</div>',
                    unsafe_allow_html=True)
        a, b, c = st.columns(3)
        with a:
            condition = st.selectbox("État", options("condition"))
        with b:
            region = st.selectbox("Région", options("region"), format_func=str.title)
        with c:
            color = st.selectbox("Couleur", options("color"))

    predict = st.button("Estimer le prix", type="primary")

# ---------------- Prediction ----------------
similar = None
with result_col:
    if not predict:
        with st.container(border=True):
            st.markdown(
                '<div class="placeholder"><div class="big">— DT</div>'
                "Renseignez les caractéristiques du véhicule puis cliquez sur "
                "<b>Estimer le prix</b>.</div>", unsafe_allow_html=True)
    else:
        row = pd.DataFrame([{
            "brand": brand, "model": model_name,
            "year": float(year), "vehicle_age": float(REF_YEAR - year),
            "mileage_km": np.nan if mileage is None else float(mileage),
            "fiscal_power": np.nan if power is None else float(power),
            "engine_size": engine_size, "fuel": fuel, "transmission": transmission,
            "body_type": body_type, "condition": condition,
            "region": region, "color": color,
        }])
        price = float(model.predict(add_features(row)[FEATURES])[0])
        low, high = error_band()

        # Position of the estimate inside the indicative range (for the marker)
        pos = 100 * (price - price * low) / (price * high - price * low)
        with st.container(border=True):
            st.markdown(f"""
<div class="result">
  <div class="label">Prix d'annonce estimé</div>
  <div class="price">{fmt(price)}</div>
  <div style="color:#64748b;font-size:.9rem">{escape(brand)} {escape(model_name)} · {year}</div>
  <div class="range">
    <div class="bar"><div class="marker" style="left:{pos:.1f}%"></div></div>
    <div class="ends">
      <span>Bas<b>{fmt(price * low)}</b></span>
      <span style="text-align:right">Haut<b>{fmt(price * high)}</b></span>
    </div>
  </div>
  <div class="note">Fourchette indicative : 80 % des annonces du jeu de test se
  trouvent dans cet intervalle. Il s'agit d'une estimation du <b>prix
  d'annonce</b>, pas d'un prix de vente garanti.</div>
</div>
""", unsafe_allow_html=True)

        # Reliability warning for rare models
        n_same = int(((train["brand"] == brand)
                      & (train["model"] == model_name)).sum())
        if n_same < 5:
            st.warning(f"Seulement {n_same} annonce(s) de ce modèle dans les données "
                       "d'entraînement : l'estimation est moins fiable.")

        # Real comparable listings, so the user can judge the estimate
        similar = train[(train["brand"] == brand)
                        & (train["model"] == model_name)
                        & ((train["year"] - year).abs() <= YEAR_WINDOW)]
        if len(similar) >= 3:
            st.info(f"Pour comparaison : {len(similar)} annonces de {brand} "
                    f"{model_name} ({year - YEAR_WINDOW}–{year + YEAR_WINDOW}) "
                    f"dans les données, prix médian réel : "
                    f"{fmt(similar['price_tnd'].median())}.")

# ---------------- Similar listings ----------------
if similar is not None and len(similar) >= 3:
    st.markdown('<div class="section-head">Annonces comparables</div>'
                f'<div class="section-sub">Annonces réelles du jeu d\'entraînement '
                f'({escape(brand)} {escape(model_name)}, année ± {YEAR_WINDOW}), '
                f'les plus proches en année. {min(len(similar), MAX_CARDS)} sur '
                f'{len(similar)} affichées.</div>', unsafe_allow_html=True)
    closest = (similar.assign(_gap=(similar["year"] - year).abs())
               .sort_values(["_gap", "price_tnd"]).head(MAX_CARDS))
    cols = st.columns(3)
    for i, (_, r) in enumerate(closest.iterrows()):
        with cols[i % 3]:
            st.markdown(listing_card(r), unsafe_allow_html=True)

# ---------------- About ----------------
metrics = final_metrics()
st.markdown('<div class="section-head">Performance du modèle</div>'
            '<div class="section-sub">Évaluation sur le jeu de test (annonces '
            'jamais vues à l\'entraînement).</div>', unsafe_allow_html=True)
cards = [("MAE", fmt(metrics["MAE"]), "Erreur absolue moyenne"),
         ("Erreur médiane", fmt(metrics["MedianAE"]), "La moitié des erreurs est inférieure")]
if "RMSE" in metrics:
    cards.append(("RMSE", fmt(metrics["RMSE"]), "Pénalise les grosses erreurs"))
if "R2" in metrics:
    cards.append(("R²", f"{metrics['R2']:.3f}", "Part de variance expliquée"))
for col, card in zip(st.columns(len(cards)), cards):
    with col:
        st.markdown(metric_card(*card), unsafe_allow_html=True)

with st.expander("À propos du modèle"):
    st.markdown(
        "- **Modèle :** XGBoost, entraîné sur les prix d'annonce originaux (V1)\n"
        f"- **Erreur moyenne (MAE) sur le test :** {fmt(metrics['MAE'])}\n"
        f"- **Erreur médiane :** {fmt(metrics['MedianAE'])}\n"
        "- **Variables les plus importantes :** âge, modèle, puissance fiscale, "
        "kilométrage\n"
        "- **Données :** 1 158 annonces Tayara.tn (2026). Le modèle prédit le "
        "**prix d'annonce**, pas le prix de vente final."
    )

st.markdown('<div class="app-footer">Projet de fin d\'études (PFE) · '
            'Prédiction du prix des voitures d\'occasion · Données Tayara.tn 2026'
            '</div>', unsafe_allow_html=True)
