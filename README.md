# Wildfire Prediction

## Data Source
Link: https://open.canada.ca/data/en/dataset/a221e7a0-4f46-4be7-9c5a-e29de9a3447e/resource/f084b62e-859c-4bb7-9a58-2b63fae6da73

## Git Repo Link
https://github.com/AISD-AI-Techniques/CST8504_Assignment_1

## Goal 
predict the wildfire's **final size class** using wildfire conditions, detection and assessment information, and the initial suppression state available when physical firefighting begins.

## Model
Two models predict a fire's **final size class** (A: up to 0.1 ha, B: 0.1-4 ha, C: 4-40 ha, D: 40-200 ha, E: over 200 ha) from what is known when firefighting starts: size and spread rate, weather, location, day of year, reporting delay, fuel type, fire type, cause, who took initial action and the forest area.

Both are trained on 2006-2021 fires (settings chosen by 5-fold cross-validation) and tested on 2022-2025 fires:

| Model | Accuracy | Macro F1 | C / D / E fires found |
|-------|----------|----------|------------------------|
| Decision tree (depth 8, balanced class weights) | 0.766 | 0.507 | 39% / 43% / 49% |
| kNN (k = 5, distance-weighted) | 0.763 | 0.467 | 23% / 9% / 27% |

The decision tree is better at the rare large classes because it can weight them more; kNN mostly predicts the common A and B classes.

## Project structure
| Path | What it is |
|------|------------|
| `business_understanding.md`, `data_understanding.md` | Problem definition and data notes |
| `data/raw/fp-historical-wildfire-data-2006-2025.csv` | Original Alberta historical wildfire data |
| `data/processed/processed_data.csv` | Cleaned data with model features, written by `src/data_processor.py` |
| `data/processed/processed_data_kNN.csv`, `processed_data_DT.csv` | Model-ready data for kNN (scaled, one-hot) and the decision tree (ordinal codes, real units) |
| `notebooks/Data_Understanding.ipynb` | Exploratory look at the raw data |
| `notebooks/Data_Processing_Understanding.ipynb` | Date parsing, cleaning and missing-data decisions, explained step by step |
| `notebooks/KNN_Modeling.ipynb`, `notebooks/DT_Modeling.ipynb` | Model training, test results and feature importance |
| `src/data_processor.py` | `DataProcessor`: parses dates, builds features, cleans the data and saves the processed CSV |
| `src/model_trainer.py` | Trains the kNN and decision tree size-class models; saves them and their plots to `models/` |
| `src/predictor.py` | `SizeClassPredictor`: loads a saved size-class model and predicts A-E from raw fire details |
| `models/size_class_knn.joblib`, `size_class_decision_tree.joblib` | Trained pipelines with test metrics (git-ignored: create them with the trainer) |
| `models/*.png` | Confusion matrices, feature importance and tree diagram from the trainer |
| `app/dashboard.py`, `app/common.py`, `app/app_pages/` | Streamlit dashboard: entry point, shared loaders and the four pages |
| `app/requirements.txt` | Pinned packages for the dashboard and Docker image only |
| `Dockerfile`, `.dockerignore` | Container image for the dashboard |


> [!IMPORTANT]
> Run commands from the project root unless noted.

## Getting started
Requires Python 3.13.

```bash
pip install -r requirements.txt
```

### 1. Process the data
`src/data_processor.py` uses paths relative to `src/`, so run it from there:

```bash
cd src
python -c "from data_processor import DataProcessor; DataProcessor().process_data()"
```

This reads the raw CSV and writes `data/processed/processed_data.csv`, then the model-ready `processed_data_kNN.csv` (scaled, one-hot encoded) and `processed_data_DT.csv` (ordinal encoded) that `model_trainer.py` reads. The processed files are already in the repository, so this step is only needed if the raw data or cleaning steps change.

### 2. Train the model
The model files are not in git, so create them before using the predictor or dashboard. Run the script from inside `src/`:

```bash
cd src
python model_trainer.py
```

This prints the cross-validation and test results, saves the plots as PNGs, and saves `models/size_class_knn.joblib` and `models/size_class_decision_tree.joblib` (about 30 seconds).

### 3. Predict from Python
```python
from datetime import datetime
from predictor import SizeClassPredictor   # with src/ on the path

p = SizeClassPredictor("Decision tree")    # or "kNN"
size_class, proba = p.predict_fire({
    "ASSESSMENT_HECTARES": 50, "FIRE_SPREAD_RATE": 10,
    "TEMPERATURE": 25, "RELATIVE_HUMIDITY": 25, "WIND_SPEED": 20, "WIND_DIRECTION": "SW",
    "LATITUDE": 56.5, "LONGITUDE": -116.0,
    "FIRE_START_DATE": datetime(2025, 7, 1, 14, 0), "REPORTED_DATE": datetime(2025, 7, 1, 15, 0),
    "FOREST_AREA": "P", "FIRE_TYPE": "Surface", "FUEL_TYPE": "C2",
    "GENERAL_CAUSE": "Lightning", "INITIAL_ACTION_BY": "HAC1H",
})
print(size_class, proba.round(2).to_dict())
```

Weather values can be `None` when they were not recorded. `p.predict(df)` and `p.predict_proba(df)` score a whole DataFrame in the processed-data format.

### 4. Run the dashboard
```bash
streamlit run app/dashboard.py
```

Open http://localhost:8501. The dashboard has four pages:
- **Overview:** dataset size, size class distribution, prediction goal, a data preview and summary statistics.
- **Explore data:** filter by year, forest area, fuel type, fire type and size class; a map, fires by year, a feature-vs-size-class box plot and a category breakdown all follow the filters.
- **Predict size class:** enter the conditions when firefighting starts, pick the model, and get the predicted class with the probability of each class.
- **Model performance:** test metrics for both models, plus the confusion matrix, feature importance and per-class results for the selected model.

### 5. Run the dashboard in Docker
Train the models first (step 2), because the image copies `models/size_class_*.joblib`. Then:

```bash
docker build -t cst8504assignment1 .
docker run -d --name wildfire-dashboard -p 5555:5555 cst8504assignment1
```

Open http://localhost:5555. The `-p 5555:5555` flag is required: `EXPOSE` in the Dockerfile only documents the port, it does not publish it. In Docker Desktop, enter `5555` as the host port under *Optional settings* when starting the container.

Stop and remove the container with `docker rm -f wildfire-dashboard`.
