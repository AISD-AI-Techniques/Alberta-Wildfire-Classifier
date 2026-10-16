import streamlit as st

st.set_page_config(page_title="Alberta Wildfire Prediction", page_icon="🔥", layout="wide")

page = st.navigation([
    st.Page("app_pages/overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("app_pages/explore.py", title="Explore data", icon=":material/bar_chart:"),
    st.Page("app_pages/predict.py", title="Predict size class", icon=":material/target:"),
    st.Page("app_pages/performance.py", title="Model performance", icon=":material/monitoring:"),
], position="sidebar")

with st.sidebar:
    st.markdown("### 🔥 Alberta wildfire prediction")
    st.caption("Predicts a wildfire's final size class (A - E) from what is known when firefighting starts.")

page.run()
