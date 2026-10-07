import pandas as pd
import numpy as np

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

        self.df["FIRE_START_DATE"]
        essential_features = self.df[['ASSESSMENT_HECTARES','FIRE_SPREAD_RATE','RELATIVE_HUMIDITY','LATITUDE', 'LONGITUDE','TEMPERATURE','INITIAL_ACTION_BY', 'WIND_SPEED', 'FUEL_TYPE', 'FIRE_TYPE', 'GENERAL_CAUSE','WIND_DIRECTION','FIRE_START_DATE','REPORTED_DATE','FIRE_NUMBER']]
        essential_features["LOG_ASSESS_HA"] = np.log10(self.df["ASSESSMENT_HECTARES"])                         
        essential_features["DAY_OF_YEAR"] = self.df["FIRE_START_DATE"].fillna(essential_features["REPORTED_DATE"]).dt.dayofyear
        essential_features["HRS_START_TO_REPORT"] = (self.df["REPORTED_DATE"] - self.df["FIRE_START_DATE"]).dt.total_seconds() / 3600
        essential_features["FOREST_AREA"] = self.df["FIRE_NUMBER"].str[0]                                      
        essential_features["IS_LARGE"] = self.df["SIZE_CLASS"].isin(["D", "E"]).astype(int) 

        essential_features.to_csv('../data/processed/processed_data.csv', index=False)
        
        print(essential_features)
