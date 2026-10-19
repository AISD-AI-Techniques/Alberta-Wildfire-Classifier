import altair as alt
import pandas as pd
import streamlit as st

from common import LABELS, MODEL_NAMES, SIZE_CLASSES, TRAIN_UNTIL_YEAR, load_data, load_model

df = load_data()
models = {name: load_model(name) for name in MODEL_NAMES}
n_test = int((df["YEAR"] > TRAIN_UNTIL_YEAR).sum())

st.title("Model performance")
st.caption(f"Comparison of machine learning models on the test dataset: {n_test:,} wildfires from "
           f"{TRAIN_UNTIL_YEAR + 1} - {df['YEAR'].max()}, never seen during training "
           f"(trained on {df['YEAR'].min()} - {TRAIN_UNTIL_YEAR}).")

# ---------------------------------------------------------------- Metrics table
with st.container(border=True):
    st.subheader("Test metrics")
    table = pd.DataFrame({name: m.metrics for name, m in models.items()}).T.rename_axis("Model")
    # Ref: https://pandas.pydata.org/docs/reference/api/pandas.io.formats.style.Styler.highlight_max.html
    st.dataframe(table.style.format("{:.3f}").highlight_max(color="rgba(46,111,216,0.25)"),
                 alt="Accuracy, precision, recall and F1 for each model on the test fires")
    st.caption("Macro averages weight the five size classes equally, so the rare D and E fires count as much as A. "
               "Weighted F1 weights each class by how many fires it has. Best value per column highlighted.")

method = st.segmented_control("Model", MODEL_NAMES, default=MODEL_NAMES[0], required=True)
model = models[method]
st.caption("Settings chosen by 5-fold cross-validation on the training years: "
           + ", ".join(f"`{k}={v}`" for k, v in model.params.items()))

left, right = st.columns([1, 1])

# ---------------------------------------------------------------- Confusion matrix
with left:
    with st.container(border=True):
        st.subheader(f"Confusion matrix ({method})")
        cm = pd.DataFrame(model.confusion_matrix, index=SIZE_CLASSES, columns=SIZE_CLASSES)
        cells = cm.rename_axis("Actual").reset_index().melt("Actual", var_name="Predicted", value_name="Fires")
        cells["Share of actual"] = cells["Fires"] / cells.groupby("Actual")["Fires"].transform("sum")
        # Heatmap with text labels, based on https://altair-viz.github.io/gallery/layered_heatmap_text.html
        base = alt.Chart(cells).encode(x=alt.X("Predicted:N", title="Predicted class", sort=SIZE_CLASSES,
                                               axis=alt.Axis(labelAngle=0, orient="bottom")),
                                       y=alt.Y("Actual:N", title="Actual class", sort=SIZE_CLASSES))
        heat = base.mark_rect().encode(
            color=alt.Color("Share of actual:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]),
                            legend=alt.Legend(format="%", title="Share of row")),
            tooltip=["Actual", "Predicted", alt.Tooltip("Fires:Q", format=","),
                     alt.Tooltip("Share of actual:Q", format=".1%")])
        text = base.mark_text(fontSize=13).encode(
            text=alt.Text("Fires:Q", format=","),
            color=alt.condition("datum['Share of actual'] > 0.5", alt.value("white"), alt.value("black")))
        st.altair_chart((heat + text).properties(height=360), alt=f"Confusion matrix for {method}")
        st.caption("Colour shows the share of each actual class predicted as each class; the diagonal is correct.")

# ---------------------------------------------------------------- Feature importance
with right:
    with st.container(border=True):
        st.subheader(f"Feature importance ({method})")
        imp = model.importance.rename(index=LABELS).rename_axis("Feature").reset_index(name="Importance")
        chart = alt.Chart(imp).mark_bar(color="#2E9E44").encode(
            y=alt.Y("Feature:N", sort="-x", title=None),
            x=alt.X("Importance:Q", title="Drop in macro F1 when shuffled"),
            tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")])
        labels = chart.mark_text(align="left", dx=3, color="gray").encode(text=alt.Text("Importance:Q", format=".3f"))
        st.altair_chart((chart + labels).properties(height=400), alt=f"Permutation feature importance for {method}")
        st.caption("Permutation importance on the test fires: how much macro F1 falls when one feature's values "
                   "are shuffled. The same method is used for both models so they can be compared.")

# ---------------------------------------------------------------- Per-class results
with st.container(border=True):
    st.subheader(f"Results by size class ({method})")
    per_class = pd.DataFrame({
        "Test fires": cm.sum(axis=1),
        "Correctly found (recall)": [cm.loc[c, c] / cm.loc[c].sum() for c in SIZE_CLASSES],
        "Right when predicted (precision)": [cm.loc[c, c] / cm[c].sum() if cm[c].sum() else 0 for c in SIZE_CLASSES],
    }).rename_axis("Size class")
    # Ref: https://docs.streamlit.io/develop/api-reference/data/st.column_config/st.column_config.progresscolumn
    st.dataframe(per_class, alt=f"Recall and precision per size class for {method}",
                 column_config={"Correctly found (recall)": st.column_config.ProgressColumn(format="percent"),
                                "Right when predicted (precision)": st.column_config.ProgressColumn(format="percent")})
