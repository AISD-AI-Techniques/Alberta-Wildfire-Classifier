import sys
from datetime import date, time, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from predictor import Predictor  # noqa: E402

DATA_PATH = ROOT / "data" / "processed" / "processed_data.csv"
CAT_FEATURES = ["INITIAL_ACTION_BY", "FUEL_TYPE", "FIRE_TYPE", "GENERAL_CAUSE", "WIND_DIRECTION", "FOREST_AREA"]
LINE_COLOR = "#2E6FD8"
MUTED = "#6B7280"

st.set_page_config(page_title="Large Wildfire Predictor", page_icon="🔥", layout="wide")


@st.cache_resource
def load_predictor():
    return Predictor()


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, parse_dates=["FIRE_START_DATE", "REPORTED_DATE"])


@st.cache_data
def test_metrics(_predictor):
    """Score the saved model on the 2022-2025 hold-out years."""
    df = load_data()
    test = df[df["FIRE_START_DATE"].dt.year > 2021]
    proba = _predictor.predict_proba(test)
    pred = proba >= _predictor.threshold
    return {"fires": len(test), "large": int(test["IS_LARGE"].sum()),
            "pr_auc": average_precision_score(test["IS_LARGE"], proba),
            "base_rate": test["IS_LARGE"].mean(),
            "recall": recall_score(test["IS_LARGE"], pred),
            "precision": precision_score(test["IS_LARGE"], pred)}


def options(df, col):
    """Category choices, most common first."""
    return df[col].value_counts().index.tolist()


predictor = load_predictor()
df = load_data()

st.title("🔥 Large Wildfire Predictor")
st.caption(f"Estimates the chance that an Alberta wildfire grows **large** (size class D or E) from what is "
           f"known when it is first assessed. Model: {predictor.name}, alert cut-off {predictor.threshold:.2f}.")

tab_single, tab_batch, tab_model = st.tabs(["Single fire", "Batch prediction", "About the model"])

# ---------------------------------------------------------------- Single fire
with tab_single:
    with st.container(border=True):
        st.subheader("Fire details at assessment")
        c1, c2, c3 = st.columns(3)
        with c1:
            hectares = st.number_input("Assessed size (ha)", min_value=0.01, max_value=10000.0, value=0.5, step=0.1)
            spread = st.number_input("Spread rate (m/min)", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
            fire_type = st.selectbox("Fire type", options(df, "FIRE_TYPE"))
            fuel = st.selectbox("Fuel type", options(df, "FUEL_TYPE"),
                                help="Canadian FBP fuel type, e.g. C2 = boreal spruce, O1a = matted grass")
        with c2:
            start_day = st.date_input("Fire start date", value=date(2025, 6, 15))
            start_time = st.time_input("Fire start time", value=time(14, 0))
            report_delay = st.number_input("Hours from start to report", min_value=0.0, max_value=8760.0, value=1.0,
                                           step=0.5)
            cause = st.selectbox("General cause", options(df, "GENERAL_CAUSE"))
            action = st.selectbox("Initial action by", options(df, "INITIAL_ACTION_BY"))
        with c3:
            lat = st.number_input("Latitude", min_value=49.0, max_value=60.0, value=55.3, step=0.1)
            lon = st.number_input("Longitude", min_value=-120.0, max_value=-110.0, value=-115.2, step=0.1)
            area = st.selectbox("Forest area", sorted(df["FOREST_AREA"].unique()),
                                help="First letter of the fire number")
            no_weather = st.checkbox("Weather not recorded")

        st.subheader("Weather")
        w1, w2, w3, w4 = st.columns(4)
        temp = w1.number_input("Temperature (°C)", min_value=-40.0, max_value=45.0, value=19.0, disabled=no_weather)
        humidity = w2.number_input("Relative humidity (%)", min_value=0.0, max_value=100.0, value=40.0,
                                   disabled=no_weather)
        wind = w3.number_input("Wind speed (km/h)", min_value=0.0, max_value=90.0, value=7.0, disabled=no_weather)
        wind_dir = w4.selectbox("Wind direction", options(df, "WIND_DIRECTION"), disabled=no_weather)

    start = datetime.combine(start_day, start_time)
    fire = {"ASSESSMENT_HECTARES": hectares, "FIRE_SPREAD_RATE": spread,
            "TEMPERATURE": None if no_weather else temp,
            "RELATIVE_HUMIDITY": None if no_weather else humidity,
            "WIND_SPEED": None if no_weather else wind,
            "WIND_DIRECTION": "Missing" if no_weather else wind_dir,
            "LATITUDE": lat, "LONGITUDE": lon,
            "FIRE_START_DATE": start, "REPORTED_DATE": start + pd.Timedelta(hours=report_delay),
            "FOREST_AREA": area, "FIRE_TYPE": fire_type, "FUEL_TYPE": fuel,
            "GENERAL_CAUSE": cause, "INITIAL_ACTION_BY": action}
    proba, alert = predictor.predict_fire(fire)

    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("Chance of becoming large", f"{proba:.0%}",
                  help=f"About {df['IS_LARGE'].mean():.1%} of all fires in the data became large.")
        if alert:
            st.error(f"**Large-fire alert** - probability is at or above the {predictor.threshold:.2f} cut-off.",
                     icon="🚨")
        else:
            st.success(f"**No alert** - probability is below the {predictor.threshold:.2f} cut-off.", icon="✅")
        st.caption("The cut-off favours catching large fires over avoiding false alarms (chosen by F2 score).")

    with r2:
        # What-if: vary the assessed size, keep every other input fixed
        sizes = np.logspace(-2, 3, 60)
        X = pd.concat([predictor.build_features({**fire, "ASSESSMENT_HECTARES": s}) for s in sizes])
        curve = predictor.predict_proba(X)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sizes, y=curve, mode="lines", line=dict(color=LINE_COLOR, width=2),
                                 name="Probability",
                                 hovertemplate="Assessed size %{x:.2f} ha<br>Probability %{y:.0%}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[hectares], y=[proba], mode="markers", name="This fire",
                                 marker=dict(color=LINE_COLOR, size=11, line=dict(color="white", width=2)),
                                 hovertemplate="This fire<br>%{x:.2f} ha, %{y:.0%}<extra></extra>"))
        fig.add_hline(y=predictor.threshold, line=dict(color=MUTED, width=1, dash="dash"),
                      annotation_text=f"Alert cut-off {predictor.threshold:.2f}", annotation_position="top left",
                      annotation_font_color=MUTED)
        fig.update_layout(title="What if the fire were a different size at assessment?", height=360,
                          margin=dict(l=10, r=10, t=50, b=10), showlegend=False, hovermode="closest",
                          xaxis=dict(title="Assessed size (ha, log scale)", type="log", showgrid=False),
                          yaxis=dict(title="Chance of becoming large", tickformat=".0%", range=[0, 1],
                                     gridcolor="rgba(128,128,128,0.15)"))
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------ Batch prediction
with tab_batch:
    st.subheader("Score many fires from a CSV")
    st.markdown("Upload a CSV with the model's feature columns, in the same format as "
                "`data/processed/processed_data.csv`. If it also has `IS_LARGE`, the dashboard reports "
                "how well the alerts matched the real outcomes.")
    with st.expander("Required columns"):
        st.code(", ".join(predictor.features))

    upload = st.file_uploader("CSV file", type="csv")
    if upload is not None:
        batch = pd.read_csv(upload)
        missing = [c for c in predictor.features if c not in batch.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            batch[CAT_FEATURES] = batch[CAT_FEATURES].fillna("Missing").astype(str)
            proba = predictor.predict_proba(batch)
            batch["PROBABILITY_LARGE"] = proba.round(3)
            batch["ALERT"] = (proba >= predictor.threshold).astype(int)

            m1, m2, m3 = st.columns(3)
            m1.metric("Fires scored", f"{len(batch):,}")
            m2.metric("Large-fire alerts", f"{batch['ALERT'].sum():,}", f"{batch['ALERT'].mean():.1%} of fires",
                      delta_color="off")
            if "IS_LARGE" in batch.columns:
                caught = batch.loc[batch["IS_LARGE"] == 1, "ALERT"].mean()
                m3.metric("Large fires caught (recall)", f"{caught:.0%}")

            st.dataframe(batch.sort_values("PROBABILITY_LARGE", ascending=False), width="stretch",
                         hide_index=True)
            st.download_button("Download predictions", batch.to_csv(index=False), "predictions.csv", "text/csv")

# ------------------------------------------------------------- About the model
with tab_model:
    m = test_metrics(predictor)
    st.subheader("Performance on unseen fires (2022-2025)")
    st.markdown(f"The model was trained on 2006-2021 fires and tested once on {m['fires']:,} later fires, "
                f"{m['large']} of which became large.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Large fires caught (recall)", f"{m['recall']:.0%}")
    k2.metric("Alerts that were real (precision)", f"{m['precision']:.0%}")
    k3.metric("PR-AUC", f"{m['pr_auc']:.3f}", f"random guess {m['base_rate']:.3f}", delta_color="off")
    k4.metric("Alert cut-off", f"{predictor.threshold:.2f}")

    st.subheader("How it works")
    st.markdown(f"""
- **Model:** {predictor.name} with balanced class weights, because only about 3% of fires become large.
- **Inputs:** {len(predictor.features)} features known at assessment - size and spread rate, weather, location,
  day of year, reporting delay, fuel, fire type, cause, who acted first and the forest area.
- **Missing weather** is filled inside the pipeline with training-year medians, and a flag tells the model
  the value was blank.
- **Biggest driver:** the fire's size at assessment, followed by its spread rate (permutation importance in
  `notebooks/Modeling.ipynb`).
- **Limits:** the model learns from past Alberta fires only and gives a risk estimate, not a forecast of
  final size. Treat it as decision support alongside expert judgement.
""")
