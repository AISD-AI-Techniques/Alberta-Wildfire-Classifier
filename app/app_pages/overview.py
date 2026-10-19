import altair as alt
import pandas as pd
import streamlit as st

from common import LABELS, SIZE_CLASSES, SIZE_COLORS, SIZE_RANGES, load_data, load_model, MODEL_NAMES

df = load_data()
features = load_model(MODEL_NAMES[0]).features

st.title("Dataset overview")
st.info("This application uses historical Alberta wildfire data (2006 - 2025) to predict the final wildfire "
        "size class using information available when physical suppression starts.", icon=":material/info:")

with st.container(horizontal=True):
    # Ref: https://docs.streamlit.io/develop/api-reference/data/st.metric
    st.metric("Wildfire records", f"{len(df):,}", border=True)
    st.metric("Model features", len(features), border=True)
    st.metric("Years covered", f"{df['YEAR'].min()} - {df['YEAR'].max()}", border=True)
    st.metric("Final size classes", "5 (A - E)", border=True)

left, right = st.columns([3, 2])
with left:
    with st.container(border=True):
        st.subheader("Final size class distribution")
        counts = (df["SIZE_CLASS"].value_counts().reindex(SIZE_CLASSES).rename_axis("Size class")
                  .reset_index(name="Wildfires"))
        counts["Share"] = counts["Wildfires"] / counts["Wildfires"].sum()
        counts["Size range"] = counts["Size class"].map(SIZE_RANGES)
        bars = alt.Chart(counts).mark_bar().encode(
            x=alt.X("Size class:N", sort=SIZE_CLASSES, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Wildfires:Q", title="Number of wildfires"),
            color=alt.Color("Size class:N", scale=alt.Scale(domain=SIZE_CLASSES, range=SIZE_COLORS), legend=None),
            tooltip=["Size class", "Size range", alt.Tooltip("Wildfires:Q", format=","),
                     alt.Tooltip("Share:Q", format=".1%")])
        # Count labels on bars, based on https://altair-viz.github.io/gallery/bar_chart_with_labels.html
        labels = bars.mark_text(dy=-8).encode(text=alt.Text("Wildfires:Q", format=","), color=alt.value("gray"))
        st.altair_chart((bars + labels).properties(height=300), alt="Number of wildfires in each final size class")

with right:
    with st.container(border=True):
        st.subheader(":material/target: About the prediction goal")
        st.markdown("Predict the final wildfire size class (A - E) using only the information available at the "
                    "time when physical suppression starts.\n\n"
                    "This can support early decision-making and resource allocation during wildfire response.")
        st.markdown("**Size classes**")
        st.table(pd.DataFrame({"Class": SIZE_CLASSES, "Final size": [SIZE_RANGES[c] for c in SIZE_CLASSES]})
                 .set_index("Class"))

st.subheader("Data preview")
preview_cols = ["FIRE_NUMBER", "FIRE_START_DATE", "SIZE_CLASS", "ASSESSMENT_HECTARES", "FIRE_SPREAD_RATE",
                "TEMPERATURE", "RELATIVE_HUMIDITY", "WIND_SPEED", "WIND_DIRECTION", "FUEL_TYPE", "FIRE_TYPE",
                "GENERAL_CAUSE", "INITIAL_ACTION_BY", "FOREST_AREA_NAME"]
st.dataframe(df[preview_cols].head(200).rename(columns={**LABELS, "FIRE_NUMBER": "Fire number",
                                                        "FIRE_START_DATE": "Fire start",
                                                        "FOREST_AREA_NAME": "Forest area"}),
             hide_index=True, height=300, alt="First 200 wildfire records")
st.caption(f"First 200 of {len(df):,} records.")

st.subheader("Summary statistics")
numeric = ["ASSESSMENT_HECTARES", "FIRE_SPREAD_RATE", "TEMPERATURE", "RELATIVE_HUMIDITY", "WIND_SPEED",
           "HRS_START_TO_REPORT", "DAY_OF_YEAR", "LATITUDE", "LONGITUDE"]
summary = df[numeric].describe().T.rename(index=LABELS)
summary.insert(1, "missing", len(df) - summary["count"])
st.dataframe(summary.drop(columns="count").round(2), alt="Summary statistics of the numeric features")
st.caption("Missing weather values are filled with the training median inside each model's pipeline.")
