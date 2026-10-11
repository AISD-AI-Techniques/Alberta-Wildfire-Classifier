# Wildfire Prediction

## Data Source
Link: https://open.canada.ca/data/en/dataset/a221e7a0-4f46-4be7-9c5a-e29de9a3447e/resource/f084b62e-859c-4bb7-9a58-2b63fae6da73

## Goal 
predict the wildfire's **final size class** using wildfire conditions, detection and assessment information, and the initial suppression state available when physical firefighting begins.

## Model
A random forest predicts whether a fire becomes **large** (final size class D or E) from what is known when it is first assessed: size and spread rate, weather, location, day of year, reporting delay, fuel type, fire type, cause, who took initial action and the forest area.

It is trained on 2006-2021 fires and tested on 2022-2025 fires. On those unseen fires it catches 75% of large fires, 56% of its alerts are real large fires, and it scores a PR-AUC of 0.710 (random guessing scores 0.062). The alert cut-off is 0.28, chosen to favour catching large fires over avoiding false alarms.

## Project structure
| Path | What it is |
|------|------------|
| `business_understanding.md`, `data_understanding.md` | Problem definition and data notes |
| `data/raw/fp-historical-wildfire-data-2006-2025.csv` | Original Alberta historical wildfire data |
| `data/processed/processed_data.csv` | Cleaned data with model features, written by `src/data_processor.py` |
| `notebooks/Data_Understanding.ipynb` | Exploratory look at the raw data |
| `notebooks/Data_Processing_Understanding.ipynb` | Date parsing, cleaning and missing-data decisions, explained step by step |
| `notebooks/Modeling.ipynb` | Model comparison, cut-off choice, test results and feature importance |
| `src/data_processor.py` | `DataProcessor`: parses dates, builds features, cleans the data and saves the processed CSV |
| `src/model_trainer.py` | Script version of the modeling notebook; trains the model and saves it to `models/` |
| `src/predictor.py` | `Predictor`: loads the saved model and predicts from raw fire details |
| `models/large_fire_model.joblib` | Trained model, cut-off and feature list (git-ignored: create it with the trainer) |
| `app/dashboard.py` | Streamlit dashboard |
| `app/requirements.txt` | Pinned packages for the dashboard and Docker image only |
| `Dockerfile`, `.dockerignore` | Container image for the dashboard |

## Getting started
Requires Python 3.13. Run commands from the project root unless noted.

```bash
pip install -r requirements.txt
```

### 1. Process the data
`src/data_processor.py` uses paths relative to `src/`, so run it from there:

```bash
cd src
python -c "from data_processor import DataProcessor; DataProcessor().process_data()"
```

This reads the raw CSV and writes `data/processed/processed_data.csv`. The processed file is already in the repository, so this step is only needed if the raw data or cleaning steps change.

### 2. Train the model
The model file is not in git, so create it before using the predictor or dashboard. Run all cells of `notebooks/Modeling.ipynb`, or the script from inside `src/`:

```bash
cd src
python model_trainer.py
```

This prints the cross-validation and test results, shows the charts, and saves `models/large_fire_model.joblib`.

### 3. Predict from Python
```python
from datetime import datetime
from predictor import Predictor   # with src/ on the path

p = Predictor()
proba, alert = p.predict_fire({
    "ASSESSMENT_HECTARES": 50, "FIRE_SPREAD_RATE": 10,
    "TEMPERATURE": 25, "RELATIVE_HUMIDITY": 25, "WIND_SPEED": 20, "WIND_DIRECTION": "SW",
    "LATITUDE": 56.5, "LONGITUDE": -116.0,
    "FIRE_START_DATE": datetime(2025, 7, 1, 14, 0), "REPORTED_DATE": datetime(2025, 7, 1, 15, 0),
    "FOREST_AREA": "P", "FIRE_TYPE": "Surface", "FUEL_TYPE": "C2",
    "GENERAL_CAUSE": "Lightning", "INITIAL_ACTION_BY": "HAC1H",
})
print(f"{proba:.0%} chance of becoming large, alert: {alert}")
```

Weather values can be `None` when they were not recorded. `p.predict_proba(df)` and `p.predict(df)` score a whole DataFrame in the processed-data format.

### 4. Run the dashboard
```bash
streamlit run app/dashboard.py
```

Open http://localhost:8501. The dashboard has three tabs:
- **Single fire:** enter a fire's details to get its chance of becoming large, an alert or no-alert result, and a chart of how the chance changes with the fire's size at assessment.
- **Batch prediction:** upload a CSV in the processed-data format to score many fires and download the results. If it includes `IS_LARGE`, the share of large fires caught is shown too.
- **About the model:** test-year performance and how the model works.

### 5. Run the dashboard in Docker
Train the model first (step 2), because the image copies `models/large_fire_model.joblib`. Then:

```bash
docker build -t cst8504assignment1 .
docker run -d --name wildfire-dashboard -p 5555:5555 cst8504assignment1
```

Open http://localhost:5555. The `-p 5555:5555` flag is required: `EXPOSE` in the Dockerfile only documents the port, it does not publish it. In Docker Desktop, enter `5555` as the host port under *Optional settings* when starting the container.

Stop and remove the container with `docker rm -f wildfire-dashboard`.
