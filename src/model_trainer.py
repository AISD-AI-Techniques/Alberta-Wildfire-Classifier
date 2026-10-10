import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             fbeta_score, classification_report, ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance

df = pd.read_csv("../data/processed/processed_data.csv", parse_dates=["FIRE_START_DATE", "REPORTED_DATE"])

NUM_FEATURES = ["LOG_ASSESS_HA", "FIRE_SPREAD_RATE", "RELATIVE_HUMIDITY", "TEMPERATURE", "WIND_SPEED",
                "LATITUDE", "LONGITUDE", "DAY_OF_YEAR", "HRS_START_TO_REPORT", "WEATHER_MISSING"]
CAT_FEATURES = ["INITIAL_ACTION_BY", "FUEL_TYPE", "FIRE_TYPE", "GENERAL_CAUSE", "WIND_DIRECTION", "FOREST_AREA"]
TARGET = "IS_LARGE"

X = df[NUM_FEATURES + CAT_FEATURES]
y = df[TARGET]
print(f"{len(df):,} fires, {len(NUM_FEATURES)} numeric + {len(CAT_FEATURES)} categorical features")
print("Missing numeric values (filled inside the pipeline):")
print(X.isna().sum()[lambda s: s > 0])

is_train = df["FIRE_START_DATE"].dt.year <= 2021
X_train, y_train = X[is_train], y[is_train]
X_test, y_test = X[~is_train], y[~is_train]

print(f"Train 2006-2021: {len(X_train):,} fires, {y_train.mean():.1%} large")
print(f"Test  2022-2025: {len(X_test):,} fires, {y_test.mean():.1%} large")

cat_idx = list(range(len(NUM_FEATURES), len(NUM_FEATURES) + len(CAT_FEATURES)))
to_codes = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

models = {
    "Logistic regression": make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), CAT_FEATURES)]),
        LogisticRegression(max_iter=2000, class_weight="balanced")),
    "Random forest": make_pipeline(
        ColumnTransformer([
            ("num", SimpleImputer(strategy="median", add_indicator=True), NUM_FEATURES),
            ("cat", to_codes, CAT_FEATURES)]),
        RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=0)),
    "Gradient boosting": make_pipeline(
        ColumnTransformer([("num", "passthrough", NUM_FEATURES), ("cat", to_codes, CAT_FEATURES)]),
        HistGradientBoostingClassifier(categorical_features=cat_idx, class_weight="balanced", learning_rate=0.05,
                                       max_iter=400, early_stopping=True, random_state=0)),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
rows = []
for name, model in models.items():
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=["average_precision", "roc_auc"])
    rows.append({"Model": name,
                 "PR-AUC": scores["test_average_precision"].mean(),
                 "PR-AUC std": scores["test_average_precision"].std(),
                 "ROC-AUC": scores["test_roc_auc"].mean()})
results = pd.DataFrame(rows).set_index("Model").round(3)
print(results)

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(results.index, results["PR-AUC"], xerr=results["PR-AUC std"], color="tab:blue", capsize=4)
ax.axvline(y_train.mean(), color="black", linestyle="--", linewidth=1, label=f"Random guess ({y_train.mean():.3f})")
for i, (v, sd) in enumerate(zip(results["PR-AUC"], results["PR-AUC std"])):
    ax.text(v + sd + 0.02, i, f"{v:.3f}", va="center")
ax.set_xlim(0, 1)
ax.set_xlabel("PR-AUC (higher is better)")
ax.set_ylabel("Model")
ax.set_title("Model comparison: 5-fold cross-validation on 2006-2021 fires")
ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.3)
plt.show()

BEST_MODEL = results["PR-AUC"].idxmax()
final_model = models[BEST_MODEL]
print(f"Final model: {BEST_MODEL}")

# Out-of-fold probabilities on the training years -> choose the cut-off
oof = cross_val_predict(final_model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
thresholds = np.linspace(0.05, 0.95, 91)
f2 = [fbeta_score(y_train, oof >= t, beta=2) for t in thresholds]
THRESHOLD = thresholds[int(np.argmax(f2))]
print(f"Chosen cut-off: {THRESHOLD:.2f} (training F2 = {max(f2):.3f})")

# Fit on all training years, then test once on 2022-2025
final_model.fit(X_train, y_train)
test_proba = final_model.predict_proba(X_test)[:, 1]
test_pred = (test_proba >= THRESHOLD).astype(int)

print(f"\nTest PR-AUC:  {average_precision_score(y_test, test_proba):.3f}  (random guess {y_test.mean():.3f})")
print(f"Test ROC-AUC: {roc_auc_score(y_test, test_proba):.3f}\n")
print(classification_report(y_test, test_pred, target_names=["Not large", "Large"], digits=3))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Confusion matrix at the chosen cut-off
ConfusionMatrixDisplay.from_predictions(y_test, test_pred, display_labels=["Not large", "Large"],
                                        cmap="Blues", colorbar=False, ax=axes[0])
axes[0].set_title(f"Confusion matrix, 2022-2025 test fires (cut-off {THRESHOLD:.2f})")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

# Precision-recall curve with the chosen cut-off marked
precision, recall, pr_thresholds = precision_recall_curve(y_test, test_proba)
axes[1].plot(recall, precision, color="tab:blue", linewidth=2, label=BEST_MODEL)
axes[1].axhline(y_test.mean(), color="black", linestyle="--", linewidth=1, label="Random guess")
i = np.searchsorted(pr_thresholds, THRESHOLD)
axes[1].plot(recall[i], precision[i], "o", color="tab:red", markersize=9, label=f"Chosen cut-off ({THRESHOLD:.2f})")
axes[1].set_xlabel("Recall (share of large fires caught)")
axes[1].set_ylabel("Precision (share of alerts that were large)")
axes[1].set_title("Precision-recall curve, 2022-2025 test fires")
axes[1].legend()
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()

imp = permutation_importance(final_model, X_test, y_test, scoring="average_precision", n_repeats=10, random_state=0, n_jobs=-1)
importance = pd.DataFrame({"mean": imp.importances_mean, "std": imp.importances_std}, index=X_test.columns).sort_values("mean")

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(importance.index, importance["mean"], xerr=importance["std"], color="tab:blue", capsize=3)
ax.set_xlabel("Drop in test PR-AUC when the feature is shuffled")
ax.set_ylabel("Feature")
ax.set_title(f"Permutation feature importance ({BEST_MODEL.lower()})")
ax.grid(axis="x", alpha=0.3)
plt.show()

Path("../models").mkdir(exist_ok=True)
joblib.dump({"model": final_model, "name": BEST_MODEL, "threshold": THRESHOLD, "features": NUM_FEATURES + CAT_FEATURES},
            "../models/large_fire_model.joblib")
print("Saved to ../models/large_fire_model.joblib")