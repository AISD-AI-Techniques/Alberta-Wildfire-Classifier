import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

NUM_FEATURES = ["LOG_ASSESS_HA", "FIRE_SPREAD_RATE", "RELATIVE_HUMIDITY", "TEMPERATURE", "WIND_SPEED",
                "LATITUDE", "LONGITUDE", "DAY_OF_YEAR", "HRS_START_TO_REPORT", "WEATHER_MISSING"]
CAT_FEATURES = ["INITIAL_ACTION_BY", "FUEL_TYPE", "FIRE_TYPE", "GENERAL_CAUSE", "WIND_DIRECTION", "FOREST_AREA"]


def knn_preprocessor():
    """kNN: fill number gaps with the training median, scale to mean 0 / std 1, one-hot encode text
    (categories unseen in training become all zeros)."""
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
    ])


def tree_preprocessor():
    """Decision tree: fill number gaps with the training median (no scaling), one code per text category
    (unseen categories get -1), original column names kept so the tree stays readable."""
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_FEATURES),
    ], verbose_feature_names_out=False)


class DataProcessor:

    def __init__(self):
        self.FORMATS = [
            "%Y-%m-%d %H:%M",      # 2006-04-26 13:00
            "%Y-%m-%d %H:%M:%S",   # 2006-04-26 13:00:00
            "%m/%d/%Y %H:%M",      # 4/2/2006 12:00
            "%m/%d/%y %H:%M",      # 4/2/06 12:00
        ]

        self.df = pd.read_csv("../data/raw/fp-historical-wildfire-data-2006-2025.csv", low_memory=False, dtype={"FIRE_START_DATE": str, "REPORTED_DATE": str})



    def _parse_dates(self, col):
        """Convert one column with mixed date formats to datetime."""
        text = self.df[col].astype("string").str.strip().replace("", pd.NA)
        parsed = pd.Series(pd.NaT, index=self.df.index, dtype="datetime64[ns]")
        for fmt in self.FORMATS:
            attempt = pd.to_datetime(text, format=fmt, errors="coerce")
            attempt = attempt.where(attempt.dt.year.between(2005, 2026))  # typo years -> missing
            parsed = parsed.fillna(attempt.astype("datetime64[ns]"))

        bad = text.notna() & parsed.isna()
        print(f"{col}: empty in file {text.isna().sum()}, could not convert {bad.sum()}",
            text[bad].unique()[:5].tolist())
        return parsed

    def clean_data(self, data):
        """Fix bad values and handle missing data in the essential features."""
        data = data.copy()
        text_cols = ["INITIAL_ACTION_BY", "FUEL_TYPE", "FIRE_TYPE", "GENERAL_CAUSE", "WIND_DIRECTION"]
        num_cols = ["FIRE_SPREAD_RATE", "RELATIVE_HUMIDITY", "TEMPERATURE", "WIND_SPEED"]

        # 1. Strip stray spaces in text (' S' -> 'S', '   Surface' -> 'Surface'); blank text -> missing
        for col in text_cols:
            data[col] = data[col].astype("string").str.strip().replace("", pd.NA)

        # 2. Make sure weather columns are numbers
        for col in num_cols:
            data[col] = pd.to_numeric(data[col], errors="coerce")

        # 3. Impossible values -> missing
        data.loc[data["FIRE_SPREAD_RATE"] < 0, "FIRE_SPREAD_RATE"] = np.nan                     # -1 is not a spread rate
        data.loc[data["TEMPERATURE"] > 45, "TEMPERATURE"] = np.nan                              # above Alberta's record high
        data.loc[data["HRS_START_TO_REPORT"] > 24 * 365, "HRS_START_TO_REPORT"] = np.nan        # over a year apart = date typo

        # 4. Flag fires with no weather recorded (almost all tiny fires out before assessment, so the gap is a signal)
        data["WEATHER_MISSING"] = data["RELATIVE_HUMIDITY"].isna().astype(int)

        # 5. Missing text -> its own "Missing" category instead of guessing the most common value
        data[text_cols] = data[text_cols].fillna("Missing")

        # Numeric gaps are left as NaN on purpose: the model pipeline fills them using the training data only
        print("Missing values left after cleaning (filled later in the model pipeline):")
        print(data.isna().sum()[lambda s: s > 0])
        return data

    @staticmethod
    def prepare_knn_data(data, target="IS_LARGE", train_until_year=2021):
        """Turn the processed data into all-numeric, scaled arrays that kNN can use.

        kNN measures distance between rows, so it cannot handle missing values or text,
        and features with large ranges (e.g. DAY_OF_YEAR) would drown out small ones.
        target is "IS_LARGE" (large or not) or "SIZE_CLASS" (A, B, C, D or E).
        Returns X_train, X_test, y_train, y_test and the fitted preprocessor
        (reuse preprocessor.transform() on new fires before calling predict).
        """

        # 1. Split by year so the test set is "future" fires (same split as the other models)
        start = pd.to_datetime(data["FIRE_START_DATE"])
        is_train = start.dt.year <= train_until_year
        X = data[NUM_FEATURES + CAT_FEATURES]
        y = data[target]
        X_train, X_test = X[is_train], X[~is_train]
        y_train, y_test = y[is_train].to_numpy(), y[~is_train].to_numpy()

        # 2. Numbers: fill gaps with the training median, then scale to mean 0 / std 1
        #    Text: one-hot encode; categories unseen in training become all zeros
        preprocessor = knn_preprocessor()

        # 3. Fit on training data only so nothing from the test years leaks in
        X_train = preprocessor.fit_transform(X_train)
        X_test = preprocessor.transform(X_test)

        # 4. Save the prepared rows with readable column names, the target and which split each row is in
        columns = preprocessor.get_feature_names_out()
        knn_data = pd.concat([
            pd.DataFrame(X_train, columns=columns).assign(**data.loc[is_train, ["SIZE_CLASS", "IS_LARGE"]].reset_index(drop=True), SPLIT="train"),
            pd.DataFrame(X_test, columns=columns).assign(**data.loc[~is_train, ["SIZE_CLASS", "IS_LARGE"]].reset_index(drop=True), SPLIT="test"),
        ], ignore_index=True)
        knn_data.to_csv("../data/processed/processed_data_kNN.csv", index=False)

        print(f"kNN data: train {X_train.shape}, test {X_test.shape}, target {target}")
        return X_train, X_test, y_train, y_test, preprocessor

    @staticmethod
    def prepare_decision_tree_data(data, target="IS_LARGE", train_until_year=2021):
        """Turn the processed data into numeric arrays for a decision tree.

        Trees split on one feature at a time, so scaling is not needed and the values stay
        in real units (a split reads "TEMPERATURE <= 24.5"). Text still has to become numbers,
        and missing values are filled so every row can follow a branch.
        target is "IS_LARGE" (large or not) or "SIZE_CLASS" (A, B, C, D or E).
        Returns X_train, X_test, y_train, y_test and the fitted preprocessor
        (reuse preprocessor.transform() on new fires before calling predict).
        """

        # 1. Split by year so the test set is "future" fires (same split as the other models)
        start = pd.to_datetime(data["FIRE_START_DATE"])
        is_train = start.dt.year <= train_until_year
        X = data[NUM_FEATURES + CAT_FEATURES]
        y = data[target]
        X_train, X_test = X[is_train], X[~is_train]
        y_train, y_test = y[is_train].to_numpy(), y[~is_train].to_numpy()

        # 2. Numbers: fill gaps with the training median, no scaling (WEATHER_MISSING already flags the gaps)
        #    Text: one code per category (0, 1, 2, ...) - keeps one column per feature so the tree stays readable;
        #    categories unseen in training get -1
        preprocessor = tree_preprocessor()

        # 3. Fit on training data only so nothing from the test years leaks in
        X_train = preprocessor.fit_transform(X_train)
        X_test = preprocessor.transform(X_test)

        # 4. Save the prepared rows with the original column names, the targets and which split each row is in
        columns = preprocessor.get_feature_names_out()
        tree_data = pd.concat([
            pd.DataFrame(X_train, columns=columns).assign(**data.loc[is_train, ["SIZE_CLASS", "IS_LARGE"]].reset_index(drop=True), SPLIT="train"),
            pd.DataFrame(X_test, columns=columns).assign(**data.loc[~is_train, ["SIZE_CLASS", "IS_LARGE"]].reset_index(drop=True), SPLIT="test"),
        ], ignore_index=True)
        tree_data.to_csv("../data/processed/processed_data_DT.csv", index=False)

        print(f"Decision tree data: train {X_train.shape}, test {X_test.shape}, target {target}")
        return X_train, X_test, y_train, y_test, preprocessor

    def process_data(self):
        # 1. Parse both columns with the same function
        start = self._parse_dates("FIRE_START_DATE")
        reported = self._parse_dates("REPORTED_DATE")

        # 2. Flag rows that are missing before filling anything
        self.df["START_DATE_FILLED"] = start.isna().astype(int)
        self.df["REPORTED_DATE_FILLED"] = reported.isna().astype(int)

        # 3. Fill each column from the other (they are usually about an hour apart)
        self.df["FIRE_START_DATE"] = start.fillna(reported)
        self.df["REPORTED_DATE"] = reported.fillna(start)

        # 4. Check
        for col in ["FIRE_START_DATE", "REPORTED_DATE"]:
            print(f"{col}: {self.df[col].dtype}, still missing {self.df[col].isna().sum()}")

        essential_features = self.df[['ASSESSMENT_HECTARES','FIRE_SPREAD_RATE','RELATIVE_HUMIDITY','LATITUDE', 'LONGITUDE','TEMPERATURE','INITIAL_ACTION_BY', 'WIND_SPEED', 'FUEL_TYPE', 'FIRE_TYPE', 'GENERAL_CAUSE','WIND_DIRECTION','FIRE_START_DATE','REPORTED_DATE','FIRE_NUMBER']].copy()
        essential_features["LOG_ASSESS_HA"] = np.log10(self.df["ASSESSMENT_HECTARES"])
        essential_features["DAY_OF_YEAR"] = self.df["FIRE_START_DATE"].fillna(essential_features["REPORTED_DATE"]).dt.dayofyear
        essential_features["HRS_START_TO_REPORT"] = (self.df["REPORTED_DATE"] - self.df["FIRE_START_DATE"]).dt.total_seconds() / 3600
        essential_features["FOREST_AREA"] = self.df["FIRE_NUMBER"].str[0]
        essential_features["SIZE_CLASS"] = self.df["SIZE_CLASS"].str.strip()
        essential_features["IS_LARGE"] = essential_features["SIZE_CLASS"].isin(["D", "E"]).astype(int)

        essential_features = self.clean_data(essential_features)
        essential_features.to_csv('../data/processed/processed_data.csv', index=False)

        # Model-ready files read by model_trainer.py (both keep SIZE_CLASS and IS_LARGE, so the target only sets the return value)
        self.prepare_knn_data(essential_features, target="SIZE_CLASS")
        self.prepare_decision_tree_data(essential_features, target="SIZE_CLASS")

        print(essential_features)
