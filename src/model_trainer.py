# Citation: parts of this file were first drafted with Claude (Anthropic) via Claude Code
# (commit 23ae935) and then reviewed and edited by the team. Library docs used are cited inline.
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save plots to files only, never open a window while training
# Ref: https://matplotlib.org/stable/users/explain/figure/backends.html
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (fbeta_score, accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree

from data_processor import NUM_FEATURES, CAT_FEATURES, knn_preprocessor, tree_preprocessor

MODELS_DIR = Path("../models")
MODELS_DIR.mkdir(exist_ok=True)

# Data already imputed, scaled and one-hot encoded by DataProcessor.prepare_knn_data
df_kNN = pd.read_csv("../data/processed/processed_data_kNN.csv")

TARGET = "SIZE_CLASS"          # A, B, C, D or E
SIZE_CLASSES = ["A", "B", "C", "D", "E"]

KNN_FEATURES = [c for c in df_kNN.columns if c not in ("SIZE_CLASS", "IS_LARGE", "SPLIT")]
is_train = df_kNN["SPLIT"] == "train"
X_train, y_train = df_kNN.loc[is_train, KNN_FEATURES], df_kNN.loc[is_train, TARGET]
X_test, y_test = df_kNN.loc[~is_train, KNN_FEATURES], df_kNN.loc[~is_train, TARGET]

print(f"{len(df_kNN):,} fires, {len(KNN_FEATURES)} prepared features")
print("Size class share, train 2006-2021 vs test 2022-2025:")
print(pd.DataFrame({"train": y_train.value_counts(normalize=True),
                    "test": y_test.value_counts(normalize=True)}).reindex(SIZE_CLASSES).round(3))

# Pick the number of neighbours with 5-fold cross-validation on the training years.
# Macro F1 averages the five classes equally, so the rare D and E fires count as much as A.
# StratifiedKFold + cross_validate with several metrics, from the scikit-learn docs:
# https://scikit-learn.org/stable/modules/cross_validation.html#the-cross-validate-function-and-multiple-metric-evaluation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
rows = []
for k in [5, 15, 25, 51, 101]:
    knn = KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=-1)
    scores = cross_validate(knn, X_train, y_train, cv=cv, scoring=["f1_macro", "accuracy"])
    rows.append({"k": k,
                 "Macro F1": scores["test_f1_macro"].mean(),
                 "Macro F1 std": scores["test_f1_macro"].std(),
                 "Accuracy": scores["test_accuracy"].mean()})
knn_results = pd.DataFrame(rows).set_index("k").round(3)
print(knn_results)

BEST_K = knn_results["Macro F1"].idxmax()
print(f"Best k: {BEST_K}")


def evaluate(method, model, X_test, y_test):
    """Print test scores for a fitted model and save its confusion matrix as models/<method>_confusion_matrix.png."""
    test_pred = model.predict(X_test)
    print(f"\n===== {method}: 2022-2025 test fires =====")
    print(f"Test macro F1: {fbeta_score(y_test, test_pred, beta=1, average='macro'):.3f}")
    print(classification_report(y_test, test_pred, labels=SIZE_CLASSES, digits=3, zero_division=0))

    # Example: predicted class and probability of each class for the first few test fires
    example = pd.DataFrame(model.predict_proba(X_test[:5]), columns=model.classes_).round(2)
    example.insert(0, "Predicted", test_pred[:5])
    example.insert(0, "Actual", y_test[:5].to_numpy())
    print(example)

    # Ref: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html
    disp = ConfusionMatrixDisplay.from_predictions(y_test, test_pred, labels=SIZE_CLASSES, cmap="Blues", colorbar=False)
    disp.ax_.set_title(f"{method} size class, 2022-2025 test fires")
    disp.ax_.set_xlabel("Predicted size class")
    disp.ax_.set_ylabel("Actual size class")
    path = MODELS_DIR / f"{method.replace(' ', '_')}_confusion_matrix.png"
    disp.figure_.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(disp.figure_)
    print(f"Saved {path}")
    return test_pred


# Processed data in real units, used to bundle each model with its preprocessing for the dashboard
df = pd.read_csv("../data/processed/processed_data.csv", parse_dates=["FIRE_START_DATE"])
raw_is_train = df["FIRE_START_DATE"].dt.year <= 2021
raw_X_train, raw_X_test = df.loc[raw_is_train, NUM_FEATURES + CAT_FEATURES], df.loc[~raw_is_train, NUM_FEATURES + CAT_FEATURES]
raw_y_test = df.loc[~raw_is_train, TARGET]


def save_model(method, file_stem, model, preprocessor, test_pred, params):
    """Save models/size_class_<file_stem>.joblib: preprocessing + fitted model in one pipeline that takes
    processed_data.csv columns, plus the test results the dashboard shows."""
    # Fit the same preprocessing on the same training rows that produced the prepared CSV
    # set_output(transform="pandas"): https://scikit-learn.org/stable/auto_examples/miscellaneous/plot_set_output.html
    pipeline = Pipeline([("prep", preprocessor.set_output(transform="pandas").fit(raw_X_train)), ("model", model)])
    assert (pipeline.predict(raw_X_test) == test_pred).all(), "pipeline does not reproduce the trained model"

    precision, recall, f1, _ = precision_recall_fscore_support(raw_y_test, test_pred, average="macro", zero_division=0)
    metrics = {"Accuracy": accuracy_score(raw_y_test, test_pred),
               "Precision (macro)": precision, "Recall (macro)": recall, "F1 (macro)": f1,
               "F1 (weighted)": fbeta_score(raw_y_test, test_pred, beta=1, average="weighted")}

    # Permutation importance on the original 16 features (works the same way for both models):
    # how much macro F1 drops when one feature's values are shuffled
    # Ref: https://scikit-learn.org/stable/modules/permutation_importance.html
    imp = permutation_importance(pipeline, raw_X_test, raw_y_test, scoring="f1_macro", n_repeats=3, random_state=0)
    importance = pd.Series(imp.importances_mean, index=NUM_FEATURES + CAT_FEATURES).sort_values(ascending=False)

    # Saving with joblib: https://scikit-learn.org/stable/model_persistence.html
    path = MODELS_DIR / f"size_class_{file_stem}.joblib"
    joblib.dump({"name": method, "model": pipeline, "features": NUM_FEATURES + CAT_FEATURES,
                 "classes": SIZE_CLASSES, "params": params, "metrics": metrics,
                 "confusion_matrix": confusion_matrix(raw_y_test, test_pred, labels=SIZE_CLASSES),
                 "importance": importance}, path)
    print(f"Saved {path}")


# Fit on all training years, then test once on 2022-2025
knn_model = KNeighborsClassifier(n_neighbors=BEST_K, weights="distance", n_jobs=-1)
knn_model.fit(X_train, y_train)
knn_pred = evaluate("kNN", knn_model, X_test, y_test)
save_model("kNN", "knn", knn_model, knn_preprocessor(), knn_pred, {"n_neighbors": int(BEST_K), "weights": "distance"})


# ---------------- Decision tree ----------------
# Data imputed and ordinal-encoded (no scaling) by DataProcessor.prepare_decision_tree_data
df_DT = pd.read_csv("../data/processed/processed_data_DT.csv")

DT_FEATURES = [c for c in df_DT.columns if c not in ("SIZE_CLASS", "IS_LARGE", "SPLIT")]
is_train_DT = df_DT["SPLIT"] == "train"
X_train_DT, y_train_DT = df_DT.loc[is_train_DT, DT_FEATURES], df_DT.loc[is_train_DT, TARGET]
X_test_DT, y_test_DT = df_DT.loc[~is_train_DT, DT_FEATURES], df_DT.loc[~is_train_DT, TARGET]
print(f"\n{len(df_DT):,} fires, {len(DT_FEATURES)} decision tree features")

# Pick tree depth and leaf size with the same cross-validation. class_weight="balanced" makes
# the rare C, D and E fires count more, so the tree does not just predict A and B.
rows = []
for depth in [4, 6, 8, 10, 12]:
    for leaf in [5, 20, 50]:
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, class_weight="balanced", random_state=0)
        scores = cross_validate(tree, X_train_DT, y_train_DT, cv=cv, scoring=["f1_macro", "accuracy"])
        rows.append({"max_depth": depth, "min_samples_leaf": leaf,
                     "Macro F1": scores["test_f1_macro"].mean(),
                     "Macro F1 std": scores["test_f1_macro"].std(),
                     "Accuracy": scores["test_accuracy"].mean()})
dt_results = pd.DataFrame(rows).round(3).sort_values("Macro F1", ascending=False)
print(dt_results.head(5).to_string(index=False))

best = dt_results.iloc[0]
BEST_DEPTH, BEST_LEAF = int(best["max_depth"]), int(best["min_samples_leaf"])
print(f"Best tree: max_depth={BEST_DEPTH}, min_samples_leaf={BEST_LEAF}")

dt_model = DecisionTreeClassifier(max_depth=BEST_DEPTH, min_samples_leaf=BEST_LEAF, class_weight="balanced", random_state=0)
dt_model.fit(X_train_DT, y_train_DT)
dt_pred = evaluate("Decision tree", dt_model, X_test_DT, y_test_DT)
save_model("Decision tree", "decision_tree", dt_model, tree_preprocessor(), dt_pred,
           {"max_depth": BEST_DEPTH, "min_samples_leaf": BEST_LEAF, "class_weight": "balanced"})

# Which features the tree relies on most
importance = pd.Series(dt_model.feature_importances_, index=DT_FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(importance.index, importance.values, color="tab:blue")
ax.set_xlabel("Importance (share of impurity reduction)")
ax.set_title(f"Decision tree feature importance (max_depth={BEST_DEPTH})")
ax.grid(axis="x", alpha=0.3)
fig.savefig(MODELS_DIR / "Decision_tree_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved {MODELS_DIR / 'Decision_tree_feature_importance.png'}")

# Top of the tree (first 3 levels) so the main splits are readable
# Ref: https://scikit-learn.org/stable/modules/generated/sklearn.tree.plot_tree.html
fig, ax = plt.subplots(figsize=(30, 9))
plot_tree(dt_model, max_depth=3, feature_names=DT_FEATURES, class_names=list(dt_model.classes_),
          filled=True, impurity=False, proportion=True, fontsize=8, ax=ax)
ax.set_title("Decision tree: first 3 levels")
fig.savefig(MODELS_DIR / "Decision_tree_structure.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved {MODELS_DIR / 'Decision_tree_structure.png'}")
