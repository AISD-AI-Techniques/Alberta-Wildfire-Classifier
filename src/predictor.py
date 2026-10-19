# Citation: parts of this file were first drafted with Claude (Anthropic) via Claude Code
# (commit 23ae935) and then reviewed and edited by the team. Library docs used are cited inline.
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
SIZE_CLASS_MODELS = {"Decision tree": "size_class_decision_tree.joblib", "kNN": "size_class_knn.joblib"}


def build_features(fire):
    """Build one row of model features from raw inputs, using the same steps as DataProcessor.

    `fire` is a dict with ASSESSMENT_HECTARES, FIRE_SPREAD_RATE, RELATIVE_HUMIDITY, TEMPERATURE,
    WIND_SPEED, LATITUDE, LONGITUDE, FIRE_START_DATE, REPORTED_DATE (datetimes), FIRE_NUMBER or
    FOREST_AREA, and the text columns INITIAL_ACTION_BY, FUEL_TYPE, FIRE_TYPE, GENERAL_CAUSE,
    WIND_DIRECTION. Weather values may be None when they were not recorded.
    """
    row = {k: fire.get(k) for k in ["FIRE_SPREAD_RATE", "RELATIVE_HUMIDITY", "TEMPERATURE", "WIND_SPEED",
                                   "LATITUDE", "LONGITUDE"]}
    row = {k: np.nan if v is None else float(v) for k, v in row.items()}

    start = pd.Timestamp(fire["FIRE_START_DATE"])
    reported = pd.Timestamp(fire["REPORTED_DATE"])
    row["LOG_ASSESS_HA"] = np.log10(fire["ASSESSMENT_HECTARES"])
    row["DAY_OF_YEAR"] = start.dayofyear
    row["HRS_START_TO_REPORT"] = (reported - start).total_seconds() / 3600
    row["FOREST_AREA"] = fire.get("FOREST_AREA") or str(fire["FIRE_NUMBER"])[0]

    # Same impossible-value rules as DataProcessor.clean_data
    if row["FIRE_SPREAD_RATE"] < 0:
        row["FIRE_SPREAD_RATE"] = np.nan
    if row["TEMPERATURE"] > 45:
        row["TEMPERATURE"] = np.nan
    if not 0 <= row["HRS_START_TO_REPORT"] <= 24 * 365:
        row["HRS_START_TO_REPORT"] = np.nan
    row["WEATHER_MISSING"] = int(np.isnan(row["RELATIVE_HUMIDITY"]))

    for col in ["INITIAL_ACTION_BY", "FUEL_TYPE", "FIRE_TYPE", "GENERAL_CAUSE", "WIND_DIRECTION"]:
        row[col] = (fire.get(col) or "").strip() or "Missing"

    return pd.DataFrame([row])


class SizeClassPredictor:
    """Loads a saved size-class model (kNN or decision tree) and predicts the final size class A-E."""

    def __init__(self, method="Decision tree"):
        # Loading with joblib: https://scikit-learn.org/stable/model_persistence.html
        bundle = joblib.load(MODELS_DIR / SIZE_CLASS_MODELS[method])
        self.name = bundle["name"]
        self.model = bundle["model"]          # preprocessing + classifier in one pipeline
        self.features = bundle["features"]
        self.classes = bundle["classes"]
        self.params = bundle["params"]
        self.metrics = bundle["metrics"]
        self.confusion_matrix = bundle["confusion_matrix"]
        self.importance = bundle["importance"]

    def predict(self, X):
        """Size class (A-E) for each row of processed-data columns."""
        return self.model.predict(X[self.features])

    def predict_proba(self, X):
        """Probability of each size class, one column per class A-E."""
        proba = self.model.predict_proba(X[self.features])
        return pd.DataFrame(proba, columns=self.model.classes_, index=X.index)[self.classes]

    def predict_fire(self, fire):
        """Predict a single fire from raw inputs; returns (size class, probabilities by class)."""
        X = build_features(fire)
        return self.predict(X)[0], self.predict_proba(X).iloc[0]
