# Business Understanding — Alberta Wildfire Final Size Classification

> **Progress status:** In progress  
> This document records only the **Business Understanding** phase of CRISP-DM. Dataset profiling and feature-quality analysis belong in the Data Understanding document.

---

## 1. Determine Business Objectives

### Project objective

The objective is to build a machine-learning application that predicts the **final size class of an Alberta wildfire (A–E)** using information available up to the moment when **physical wildfire suppression begins**.

### Business / operational question

> **Using the information available when physical firefighting begins, can we predict the wildfire's final size class?**

The intent is to estimate the eventual severity category of a wildfire at the beginning of active suppression, before later suppression outcomes are known.

### Prediction point

The prediction point is the moment represented by:

`fire_fighting_start_date`

This is when the initial-action resource begins physical suppression of the wildfire.

The initial assessment is therefore treated as an earlier information stage rather than the prediction point itself.

### Scope

The project is intentionally scoped as a course machine-learning product rather than a complete operational wildfire forecasting system.

The final product is expected to include:

- a reproducible data-processing pipeline;
- supervised classification models;
- model comparison using appropriate multiclass metrics;
- a Streamlit dashboard for exploration and prediction;
- saved preprocessing and model artifacts;
- Git/GitHub collaboration;
- Docker packaging for reproducible execution.

### Business success criteria

The project will be considered successful if it produces a usable and reproducible prediction application that:

- makes predictions using only information available at or before physical suppression begins;
- avoids future-information leakage;
- provides meaningful multiclass predictions for wildfire size classes A–E;
- communicates model performance clearly;
- can be run from a fresh clone through Docker.

---

## 2. Assess Situation

### Available resources

The project currently has:

- the Alberta historical wildfire dataset covering 2006–2025;
- the official Alberta wildfire data dictionary;
- Python and the standard data-science stack required by the assignment;
- GitHub for source control and project tracking;
- Streamlit for the dashboard;
- Docker for deployment.

### Main constraints

- The assignment timeline is limited, so Business Understanding and Data Understanding will remain focused.
- The dataset is historical and contains information from several stages of each wildfire lifecycle in the same record.
- Some attributes may represent information updated after the wildfire event even if the field conceptually refers to an earlier stage.
- Large final wildfire classes may be less frequent than smaller classes.
- Missing values may reduce the number of usable records or features.

### Main risks

1. **Data leakage** — fields recorded after physical suppression begins may reveal the eventual outcome.
2. **Timing integrity** — some historical values may have been corrected or finalized later and therefore may not truly have been available at prediction time.
3. **Class imbalance** — final size classes may not be evenly represented.
4. **Missing data** — important assessment or suppression-start variables may have substantial missingness.
5. **Strong predictor dominance** — `fire_fighting_start_size` may dominate prediction because it already represents the wildfire's size at intervention. Its influence will need to be evaluated rather than automatically treated as leakage.

### Assumptions

- The prediction is made immediately when physical suppression starts.
- Information known at or before that point may be considered for modeling.
- Information generated after that point is excluded.
- Final feature inclusion will be decided only after Data Understanding and Data Preparation.

---

## 3. Determine Data Mining Goals

### Machine-learning task

This is a **multiclass classification** problem.

### Target

`size_class`

The target contains five final wildfire size classes:

| Class | Final area burned |
|---|---:|
| A | 0 to 0.1 ha |
| B | > 0.1 to 4.0 ha |
| C | > 4.0 to 40.0 ha |
| D | > 40.0 to 200 ha |
| E | > 200 ha |

### Prediction boundary

Only information available **at or before the start of physical suppression** should be eligible for the model.

```text
Fire starts
    ↓
Discovery
    ↓
Reporting / dispatch
    ↓
Initial assessment
    ↓
Initial-action resource identified
    ↓
PHYSICAL SUPPRESSION STARTS   ← PREDICTION POINT
──────────────────────────────────────────────────
    ↓
Further suppression activity
    ↓
Being Held
    ↓
Under Control
    ↓
Turned Over
    ↓
Extinguished
    ↓
Final size class
```

### Data-mining success criteria

The modeling stage should:

- compare at least two supervised classification models;
- outperform a simple majority-class baseline;
- evaluate accuracy, precision, recall, and F1-score;
- place particular emphasis on **macro F1** and per-class performance if classes are imbalanced;
- use a confusion matrix to understand class-level errors;
- use the test set only for final evaluation;
- return class probabilities in the Streamlit prediction interface.

---

## 4. Produce Project Plan

The project will follow the six CRISP-DM phases, with one progress document per phase:

1. **Business Understanding** — define the problem, scope, prediction point, target, goals, constraints, and success criteria.
2. **Data Understanding** — review the data dictionary, inspect the dataset, study distributions, missing values, identifiers, temporal fields, and possible leakage.
3. **Data Preparation** — finalize usable features, clean data, engineer features, encode/scale, split datasets, and save processed data.
4. **Modeling** — train baseline and candidate classifiers and tune promising models.
5. **Evaluation** — compare models, analyze errors, select the final model, and perform final test evaluation.
6. **Deployment** — integrate the final pipeline into Streamlit, package with Docker, and finalize project documentation/demo.

### Current progress

- Prediction problem defined.
- Target confirmed as `size_class`.
- Prediction point revised from initial assessment to **start of physical suppression**.
- Initial scope and success criteria defined.
- Preliminary dataset-field analysis started.
- Full dataset profiling is still pending in the Data Understanding phase.

### Next step

Continue **Data Understanding** by inspecting the actual dataset dimensions, data types, class distribution, missing values, duplicates, temporal consistency, and potential leakage.
