# Citation: parts of this file were first drafted with Claude (Anthropic) via Claude Code
# (commit 23ae935) and then reviewed and edited by the team. Library docs used are cited inline.
from datetime import date, datetime, time

import altair as alt
import pandas as pd
import streamlit as st

from common import FOREST_AREAS, MODEL_NAMES, SIZE_CLASSES, SIZE_COLORS, SIZE_RANGES, load_data, load_model, options

df = load_data()

st.title("Predict final wildfire size class")
st.caption("Enter the conditions available at the time when physical suppression starts.")

left, right = st.columns([3, 2])

# ---------------------------------------------------------------- Inputs
with left:
    # Ref: https://docs.streamlit.io/develop/concepts/architecture/forms
    with st.form("fire_conditions", border=True):
        st.subheader("Wildfire conditions")
        method = st.segmented_control("Model", MODEL_NAMES, default=MODEL_NAMES[0], required=True)

        c1, c2 = st.columns(2)
        with c1:
            area = st.selectbox("Forest area", sorted(FOREST_AREAS), index=sorted(FOREST_AREAS).index("S"),
                                format_func=lambda a: f"{FOREST_AREAS[a]} ({a})")
            cause = st.selectbox("General cause", options(df, "GENERAL_CAUSE"))
            action = st.selectbox("Initial action by", options(df, "INITIAL_ACTION_BY"))
            hectares = st.number_input("Assessment size (ha)", min_value=0.01, max_value=10000.0, value=2.5,
                                       step=0.5, help="Fire size when firefighting started")
            spread = st.number_input("Fire spread rate (m/min)", min_value=0.0, max_value=100.0, value=4.0, step=0.5)
            fire_type = st.selectbox("Fire type", options(df, "FIRE_TYPE"))
            fuels = options(df, "FUEL_TYPE")
            fuel = st.selectbox("Fuel type", fuels, index=fuels.index("C2"),
                                help="Canadian FBP fuel type, e.g. C2 = boreal spruce, O1a = matted grass")
        with c2:
            temp = st.number_input("Temperature (°C)", min_value=-40.0, max_value=45.0, value=27.0)
            humidity = st.number_input("Relative humidity (%)", min_value=0.0, max_value=100.0, value=30.0)
            wind = st.number_input("Wind speed (km/h)", min_value=0.0, max_value=90.0, value=18.0)
            wind_dirs = options(df, "WIND_DIRECTION")
            wind_dir = st.selectbox("Wind direction", wind_dirs, index=wind_dirs.index("SW"))
            no_weather = st.checkbox("Weather not recorded", help="Ignore the four weather inputs above")
            start_day = st.date_input("Fire start date", value=date(2025, 7, 15))
            start_time = st.time_input("Fire start time", value=time(15, 0))
            report_delay = st.number_input("Hours from start to report", min_value=0.0, max_value=8760.0,
                                           value=0.5, step=0.5)

        with st.expander("Location"):
            l1, l2 = st.columns(2)
            lat = l1.number_input("Latitude", min_value=49.0, max_value=60.0, value=55.3, step=0.1)
            lon = l2.number_input("Longitude", min_value=-120.0, max_value=-110.0, value=-115.2, step=0.1)

        submitted = st.form_submit_button("Predict final size class", icon=":material/auto_awesome:",
                                          type="primary", width="stretch")

if submitted:
    start = datetime.combine(start_day, start_time)
    # Keep the last input across reruns: https://docs.streamlit.io/develop/concepts/architecture/session-state
    st.session_state.prediction_input = (method, {
        "ASSESSMENT_HECTARES": hectares, "FIRE_SPREAD_RATE": spread,
        "TEMPERATURE": None if no_weather else temp,
        "RELATIVE_HUMIDITY": None if no_weather else humidity,
        "WIND_SPEED": None if no_weather else wind,
        "WIND_DIRECTION": "Missing" if no_weather else wind_dir,
        "LATITUDE": lat, "LONGITUDE": lon,
        "FIRE_START_DATE": start, "REPORTED_DATE": start + pd.Timedelta(hours=report_delay),
        "FOREST_AREA": area, "FIRE_TYPE": fire_type, "FUEL_TYPE": fuel,
        "GENERAL_CAUSE": cause, "INITIAL_ACTION_BY": action})

# ---------------------------------------------------------------- Result
with right:
    with st.container(border=True):
        st.subheader("Prediction result")
        if "prediction_input" not in st.session_state:
            st.info("Enter the wildfire conditions and press **Predict final size class**.",
                    icon=":material/arrow_back:")
        else:
            method, fire = st.session_state.prediction_input
            model = load_model(method)
            size_class, proba = model.predict_fire(fire)

            color = dict(zip(SIZE_CLASSES, SIZE_COLORS))[size_class]
            with st.container(border=True, horizontal_alignment="center"):
                st.markdown("**Predicted final size class**")
                st.markdown(f"<p style='font-size:5rem;font-weight:700;line-height:1;margin:0;color:{color}'>"
                            f"{size_class}</p>", unsafe_allow_html=True)
                st.caption(f"Final size {SIZE_RANGES[size_class]} · {proba[size_class]:.0%} probability · "
                           f"{method}")

            st.markdown("**Prediction probabilities**")
            probs = proba.rename_axis("Size class").reset_index(name="Probability")
            bars = alt.Chart(probs).mark_bar().encode(
                y=alt.Y("Size class:N", sort=SIZE_CLASSES, title=None),
                x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                color=alt.Color("Size class:N", scale=alt.Scale(domain=SIZE_CLASSES, range=SIZE_COLORS),
                                legend=None),
                tooltip=["Size class", alt.Tooltip("Probability:Q", format=".1%")])
            text = bars.mark_text(align="left", dx=4).encode(text=alt.Text("Probability:Q", format=".0%"),
                                                             color=alt.value("gray"))
            st.altair_chart((bars + text).properties(height=220), alt="Probability of each final size class")

    st.info("The prediction uses the selected machine learning model and the same preprocessing pipeline "
            "used during training. Treat it as decision support alongside expert judgement.",
            icon=":material/info:")
