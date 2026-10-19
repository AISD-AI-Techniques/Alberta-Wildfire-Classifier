import altair as alt
import plotly.express as px
import streamlit as st

from common import FOREST_AREAS, LABELS, SIZE_CLASSES, SIZE_COLORS, SIZE_RANGES, load_data, options

df = load_data()
size_scale = alt.Scale(domain=SIZE_CLASSES, range=SIZE_COLORS)

st.title("Explore Alberta wildfire data")

# ---------------------------------------------------------------- Filters
with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    years = c1.slider("Year", int(df["YEAR"].min()), int(df["YEAR"].max()),
                      (int(df["YEAR"].min()), int(df["YEAR"].max())))
    areas = c2.multiselect("Forest area", sorted(FOREST_AREAS), format_func=FOREST_AREAS.get, placeholder="All")
    fuels = c3.multiselect("Fuel type", options(df, "FUEL_TYPE"), placeholder="All")
    fire_types = c4.multiselect("Fire type", options(df, "FIRE_TYPE"), placeholder="All")
    # Ref: https://docs.streamlit.io/develop/api-reference/widgets/st.pills
    classes = st.pills("Final size class", SIZE_CLASSES, selection_mode="multi", default=SIZE_CLASSES)

data = df[df["YEAR"].between(*years) & df["SIZE_CLASS"].isin(classes)]
for col, chosen in [("FOREST_AREA", areas), ("FUEL_TYPE", fuels), ("FIRE_TYPE", fire_types)]:
    if chosen:  # empty selection means "all"
        data = data[data[col].isin(chosen)]

if data.empty:
    st.warning("No wildfires match these filters.", icon=":material/filter_alt_off:")
    st.stop()

st.caption(f"Showing **{len(data):,}** of {len(df):,} wildfires.")

# ---------------------------------------------------------------- Map and yearly counts
left, right = st.columns([1, 1])
with left:
    with st.container(border=True):
        st.subheader("Wildfire locations (coloured by final size class)")
        # Draw the rare large fires last so they sit on top of the many small ones
        points = data.sort_values("SIZE_CLASS")
        # Ref: https://plotly.com/python/tile-scatter-maps/
        fig = px.scatter_map(points, lat="LATITUDE", lon="LONGITUDE", color="SIZE_CLASS",
                             category_orders={"SIZE_CLASS": SIZE_CLASSES},
                             color_discrete_map=dict(zip(SIZE_CLASSES, SIZE_COLORS)),
                             hover_data={"FIRE_NUMBER": True, "ASSESSMENT_HECTARES": True, "GENERAL_CAUSE": True,
                                         "LATITUDE": False, "LONGITUDE": False},
                             labels=LABELS | {"FIRE_NUMBER": "Fire number"},
                             zoom=4, center={"lat": 55.0, "lon": -115.0}, height=470, map_style="carto-positron")
        fig.update_traces(marker=dict(size=5, opacity=0.7))
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0),
                          legend=dict(title="Size class", x=0.01, y=0.01, bgcolor="rgba(255,255,255,0.8)"))
        st.plotly_chart(fig, width="stretch")

with right:
    with st.container(border=True):
        st.subheader("Wildfires by year")
        by_year = data.groupby(["YEAR", "SIZE_CLASS"]).size().reset_index(name="Wildfires")
        # Stacked bar chart, based on https://altair-viz.github.io/gallery/stacked_bar_chart.html
        chart = alt.Chart(by_year).mark_bar().encode(
            x=alt.X("YEAR:O", title="Year", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("Wildfires:Q", title="Number of wildfires"),
            color=alt.Color("SIZE_CLASS:N", title="Size class", scale=size_scale),
            order=alt.Order("SIZE_CLASS:N"),
            tooltip=[alt.Tooltip("YEAR:O", title="Year"), alt.Tooltip("SIZE_CLASS:N", title="Size class"),
                     alt.Tooltip("Wildfires:Q", format=",")])
        st.altair_chart(chart.properties(height=400), alt="Number of wildfires per year, stacked by size class")

# ---------------------------------------------------------------- Feature and category comparisons
left, right = st.columns([1, 1])
with left:
    with st.container(border=True):
        st.subheader("Conditions vs final size class")
        numeric = ["ASSESSMENT_HECTARES", "FIRE_SPREAD_RATE", "TEMPERATURE", "RELATIVE_HUMIDITY", "WIND_SPEED",
                   "HRS_START_TO_REPORT", "DAY_OF_YEAR"]
        feature = st.selectbox("Feature", numeric, format_func=LABELS.get)
        values = data[["SIZE_CLASS", feature]].dropna()
        log = feature == "ASSESSMENT_HECTARES"
        values = values[values[feature] > 0] if log else values
        # Box plot, based on https://altair-viz.github.io/gallery/boxplot.html
        chart = alt.Chart(values).mark_boxplot(size=40, outliers={"size": 6, "opacity": 0.3}).encode(
            x=alt.X("SIZE_CLASS:N", title="Final size class", sort=SIZE_CLASSES, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{feature}:Q", title=LABELS[feature] + (" - log scale" if log else ""),
                    scale=alt.Scale(type="log") if log else alt.Scale(zero=False)),
            color=alt.Color("SIZE_CLASS:N", scale=size_scale, legend=None))
        st.altair_chart(chart.properties(height=360), alt=f"{LABELS[feature]} by final size class")
        if log:
            st.caption("Size when firefighting started rises steadily with the final size class.")

with right:
    with st.container(border=True):
        st.subheader("Size class mix by category")
        category = st.selectbox("Category", ["GENERAL_CAUSE", "FUEL_TYPE", "FIRE_TYPE", "INITIAL_ACTION_BY",
                                             "WIND_DIRECTION", "FOREST_AREA_NAME"],
                                format_func=lambda c: "Forest area" if c == "FOREST_AREA_NAME" else LABELS[c])
        mix = data.groupby([category, "SIZE_CLASS"]).size().reset_index(name="Wildfires")
        mix["Share"] = mix["Wildfires"] / mix.groupby(category)["Wildfires"].transform("sum")
        order = data[category].value_counts().index.tolist()
        # stack="normalize", based on https://altair-viz.github.io/gallery/normalized_stacked_bar_chart.html
        chart = alt.Chart(mix).mark_bar().encode(
            y=alt.Y(f"{category}:N", title=None, sort=order),
            x=alt.X("Wildfires:Q", stack="normalize", title="Share of wildfires", axis=alt.Axis(format="%")),
            color=alt.Color("SIZE_CLASS:N", title="Size class", scale=size_scale),
            order=alt.Order("SIZE_CLASS:N"),
            tooltip=[alt.Tooltip(f"{category}:N", title="Category"), alt.Tooltip("SIZE_CLASS:N", title="Size class"),
                     alt.Tooltip("Wildfires:Q", format=","), alt.Tooltip("Share:Q", format=".1%")])
        st.altair_chart(chart.properties(height=360), alt="Share of each size class within each category")
        st.caption("Categories sorted by number of wildfires, most common at the top. "
                   + ", ".join(f"{c}: {r}" for c, r in SIZE_RANGES.items()) + ".")
