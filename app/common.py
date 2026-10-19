"""Shared data loading, models and constants for the dashboard pages."""
# Citation: parts of this file were first drafted with Claude (Anthropic) via Claude Code
# (commit 23ae935) and then reviewed and edited by the team. Library docs used are cited inline.
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from predictor import SizeClassPredictor, SIZE_CLASS_MODELS  # noqa: E402

DATA_PATH = ROOT / "data" / "processed" / "processed_data.csv"
TRAIN_UNTIL_YEAR = 2021
MODEL_NAMES = list(SIZE_CLASS_MODELS)  # "Decision tree", "kNN"

SIZE_CLASSES = ["A", "B", "C", "D", "E"]
SIZE_COLORS = ["#2E9E44", "#8BC34A", "#F2C624", "#F39C34", "#E04B3A"]
SIZE_RANGES = {"A": "up to 0.1 ha", "B": "0.1 - 4 ha", "C": "4 - 40 ha", "D": "40 - 200 ha", "E": "over 200 ha"}

FOREST_AREAS = {"C": "Calgary", "E": "Edson", "G": "Grande Prairie", "H": "High Level", "L": "Lac La Biche",
                "M": "Fort McMurray", "P": "Peace River", "R": "Rocky Mountain House", "S": "Slave Lake",
                "W": "Whitecourt"}

# Readable names for the model features
LABELS = {"LOG_ASSESS_HA": "Assessment size (log10 ha)", "ASSESSMENT_HECTARES": "Assessment size (ha)",
          "FIRE_SPREAD_RATE": "Fire spread rate (m/min)", "RELATIVE_HUMIDITY": "Relative humidity (%)",
          "TEMPERATURE": "Temperature (°C)", "WIND_SPEED": "Wind speed (km/h)", "LATITUDE": "Latitude",
          "LONGITUDE": "Longitude", "DAY_OF_YEAR": "Day of year", "HRS_START_TO_REPORT": "Hours from start to report",
          "WEATHER_MISSING": "Weather not recorded", "INITIAL_ACTION_BY": "Initial action by",
          "FUEL_TYPE": "Fuel type", "FIRE_TYPE": "Fire type", "GENERAL_CAUSE": "General cause",
          "WIND_DIRECTION": "Wind direction", "FOREST_AREA": "Forest area", "SIZE_CLASS": "Final size class",
          "YEAR": "Year"}


# st.cache_data for data, st.cache_resource for models:
# https://docs.streamlit.io/develop/concepts/architecture/caching
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["FIRE_START_DATE", "REPORTED_DATE"])
    df["YEAR"] = df["FIRE_START_DATE"].dt.year
    df["FOREST_AREA_NAME"] = df["FOREST_AREA"].map(FOREST_AREAS)
    return df


@st.cache_resource
def load_model(method):
    return SizeClassPredictor(method)


def options(df, col):
    """Category choices, most common first."""
    return df[col].value_counts().index.tolist()
