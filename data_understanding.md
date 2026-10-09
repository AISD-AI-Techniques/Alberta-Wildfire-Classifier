# Data Understanding — Alberta Wildfire Final Size Classification

> **Progress status:** In progress  
> This document records only the **Data Understanding** phase of CRISP-DM. Final cleaning, feature selection, encoding, scaling, and train/validation/test splitting belong in Data Preparation.

---

## 1. Collect Initial Data

### Dataset

The project uses the Alberta historical wildfire dataset covering **2006–2025** together with the official Alberta wildfire data dictionary.

The historical table represents each wildfire through fields collected at different lifecycle stages, including:

- detection;
- reporting and dispatch;
- initial assessment;
- start of physical suppression;
- later suppression/status milestones;
- final wildfire size.

### Current understanding of record structure

The dataset is treated as a **wildfire-level historical summary table**, not as a time-series table containing one new row for every change in a wildfire.

For a wildfire such as `EWF001`, the evolution is represented through different columns in the same wildfire record, for example:

```text
discovered_size
      ↓
assessment_hectares
      ↓
fire_fighting_start_size
      ↓
first_bh_size
      ↓
first_uc_size
      ↓
first_ex_size_perimeter
      ↓
current_size
```

This interpretation will still be verified against the actual CSV by checking duplicate wildfire identifiers and record structure.

### Collection status

- Data dictionary reviewed: **partially complete**
- Raw dataset acquired: **available for project**
- Actual CSV profiling: **pending**

---

## 2. Describe Data

### Target variable

`size_class`

It represents the wildfire's final size class based on final burned area.

| Class | Final area burned |
|---|---:|
| A | 0 to 0.1 ha |
| B | > 0.1 to 4.0 ha |
| C | > 4.0 to 40.0 ha |
| D | > 40.0 to 200 ha |
| E | > 200 ha |

### Lifecycle groups in the dataset

#### A. Identification and general context

Examples:

- `year`
- `fire_number`
- `fire_name`
- `fire_origin`
- `latitude`
- `longitude`

#### B. Detection and reporting

Examples:

- `fire_start_date`
- `det_agent_type`
- `det_agent`
- `discovered_date`
- `discovered_size`
- `reported_date`

#### C. Dispatch and response before assessment

Examples:

- `dispatched_resource`
- `dispatch_date`
- `start_for_fire_date`

#### D. Initial assessment

Examples:

- `assessment_datetime`
- `assessment_hectares`
- `fire_spread_rate`
- `fire_type`
- `fire_position_on_slope`
- `weather_conditions_over_fire`
- `temperature`
- `relative_humidity`
- `wind_direction`
- `wind_speed`
- `fuel_type`

#### E. Start of physical suppression

Examples:

- `initial_action_by`
- `ia_arrival_at_fire_date`
- `ia_access`
- `fire_fighting_start_date`
- `fire_fighting_start_size`

#### F. Post-prediction suppression and outcome fields

Examples:

- `bucketing_on_fire`
- `distance_from_water_source`
- `first_bucket_drop_date`
- `first_bh_date`
- `first_bh_size`
- `first_uc_date`
- `first_uc_size`
- `first_to_date`
- `first_to_size`
- `first_ex_date`
- `first_ex_size_perimeter`
- `current_size`

### Preliminary candidate attributes available by the prediction point

These are **candidate fields identified from the data dictionary**, not the final model feature set. Final selection belongs to Data Preparation.

| Stage | Attribute | Preliminary reason for interest |
|---|---|---|
| General | `year` | Provides temporal context and may reflect long-term changes in wildfire conditions or response practices. |
| Location | `fire_number` → derive `forest_area` | The first letter identifies the forest area; the full identifier itself should not be modeled. |
| Location | `fire_origin` | Describes the type of land where the wildfire originated. |
| Detection | `det_agent_type` | Detection method may influence how early the wildfire is discovered. |
| Detection | `discovered_date` | Provides the discovery timestamp for temporal analysis. |
| Detection | `discovered_size` | Represents wildfire size when first discovered. |
| Reporting | `reported_date` | Supports analysis of discovery-to-report timing. |
| Dispatch | `dispatched_resource` | Gives context about the first Alberta Wildfire resource sent. |
| Dispatch | `dispatch_date` | Supports response-delay analysis. |
| Assessment | `assessment_datetime` | Defines when the original assessment occurred. |
| Assessment | `assessment_hectares` | Represents wildfire size at assessment. |
| Assessment | `fire_spread_rate` | Describes spread rate at initial assessment. |
| Assessment | `fire_type` | Captures observed ground, surface, or crown fire behaviour. |
| Assessment | `fire_position_on_slope` | Terrain position may influence fire behaviour. |
| Assessment | `weather_conditions_over_fire` | Describes general weather conditions during assessment. |
| Assessment | `temperature` | Environmental condition potentially related to fire behaviour. |
| Assessment | `relative_humidity` | Environmental condition potentially related to fuel dryness and spread. |
| Assessment | `wind_direction` | Describes wind direction during assessment. |
| Assessment | `wind_speed` | Wind may strongly influence fire spread. |
| Assessment | `fuel_type` | Vegetation/fuel type may strongly affect fire behaviour. |
| Suppression start | `initial_action_by` | Identifies who/resource type performs the first physical suppressive action. |
| Suppression start | `fire_fighting_start_date` | Defines the selected prediction point. |
| Suppression start | `fire_fighting_start_size` | Represents wildfire size when intervention begins. |

### Selected attribute type record

Source: saved `dataset_prediction.info()` and `dataset_prediction.dtypes` outputs in `notebooks/data_understanding.ipynb`. The selected dataset contains **27,828 rows and 24 attributes**, including the target: **1 int64, 7 float64, and 16 object** columns. Attribute names below match the notebook exactly. Semantic types describe the meaning of the values; pandas dtypes describe their current storage. Date fields are currently stored as `object` and have not yet been parsed as datetime values.

| Attribute | Role | Semantic attribute type | Observed pandas dtype from notebook |
|---|---|---|---|
| `YEAR` | Candidate predictor | Numerical, discrete (calendar year) | `int64` |
| `FIRE_NUMBER` | Identifier; source for `forest_area` | Identifier / nominal text | `object` |
| `FIRE_ORIGIN` | Candidate predictor | Categorical, nominal | `object` |
| `DETECTION_AGENT_TYPE` | Candidate predictor | Categorical, nominal | `object` |
| `DISCOVERED_DATE` | Temporal source | Temporal, datetime | `object` |
| `DISCOVERED_SIZE` | Candidate predictor | Numerical, continuous (ha) | `float64` |
| `REPORTED_DATE` | Temporal source | Temporal, datetime | `object` |
| `DISPATCHED_RESOURCE` | Candidate predictor | Categorical, nominal | `object` |
| `DISPATCH_DATE` | Temporal source | Temporal, datetime | `object` |
| `ASSESSMENT_DATETIME` | Temporal source | Temporal, datetime | `object` |
| `ASSESSMENT_HECTARES` | Candidate predictor | Numerical, continuous (ha) | `float64` |
| `FIRE_SPREAD_RATE` | Candidate predictor | Numerical, continuous | `float64` |
| `FIRE_TYPE` | Candidate predictor | Categorical, nominal | `object` |
| `FIRE_POSITION_ON_SLOPE` | Candidate predictor | Categorical; ordering to verify | `object` |
| `WEATHER_CONDITIONS_OVER_FIRE` | Candidate predictor | Categorical, nominal | `object` |
| `TEMPERATURE` | Candidate predictor | Numerical, continuous | `float64` |
| `RELATIVE_HUMIDITY` | Candidate predictor | Numerical, continuous (%) | `float64` |
| `WIND_DIRECTION` | Candidate predictor | Categorical, nominal (compass direction labels) | `object` |
| `WIND_SPEED` | Candidate predictor | Numerical, continuous | `float64` |
| `FUEL_TYPE` | Candidate predictor | Categorical, nominal | `object` |
| `INITIAL_ACTION_BY` | Candidate predictor | Categorical, nominal | `object` |
| `FIRE_FIGHTING_START_DATE` | Prediction time / temporal source | Temporal, datetime | `object` |
| `FIRE_FIGHTING_START_SIZE` | Candidate predictor | Numerical, continuous (ha) | `float64` |
| `SIZE_CLASS` | Target | Categorical, ordinal (A < B < C < D < E) | `object` |
`FOREST_AREA` is a proposed derived categorical (nominal) attribute, rather than a selected raw column. Record its dtype after derivation in Data Preparation. `SIZE_CLASS` has an inherent size ordering (A < B < C < D < E), but its current `object` dtype does not encode that order.

### Potential engineered information identified during description

These are ideas to investigate later in Data Preparation:

| Potential engineered feature | Source fields |
|---|---|
| `forest_area` | `fire_number` |
| `discovery_month` | `discovered_date` |
| `discovery_hour` | `discovered_date` |
| `assessment_month` | `assessment_datetime` |
| `discovery_to_report_delay` | `reported_date - discovered_date` |
| `report_to_dispatch_delay` | `dispatch_date - reported_date` |
| `discovery_to_assessment_delay` | `assessment_datetime - discovered_date` |
| `assessment_to_suppression_delay` | `fire_fighting_start_date - assessment_datetime` |
| `discovery_to_suppression_delay` | `fire_fighting_start_date - discovered_date` |
| `growth_discovery_to_assessment` | `assessment_hectares - discovered_size` |
| `growth_assessment_to_suppression` | `fire_fighting_start_size - assessment_hectares` |

---

## 3. Explore Data

### Completed so far

Exploration of the actual CSV has **not yet been completed**. So far, the exploration has been conceptual and based on the data dictionary.

### Required focused exploration

The following tasks remain:

- inspect dataset dimensions;
- inspect column names and data types;
- calculate summary statistics;
- analyze `size_class` distribution;
- inspect missing-value percentages;
- separate categorical and numerical variables;
- inspect unique values for important categorical fields;
- examine wildfire sizes at discovery, assessment, and suppression start;
- examine important response-time distributions;
- inspect temporal coverage by year/month;
- perform focused EDA on variables most relevant to final size class.

### Initial EDA questions

- How imbalanced are classes A–E?
- How strongly does `fire_fighting_start_size` differ across final size classes?
- Does longer `assessment_to_suppression_delay` correspond to larger final classes?
- Does higher `fire_spread_rate` correspond to larger final classes?
- Which `initial_action_by` categories are associated with different outcomes?
- How much does the fire typically grow from discovery → assessment → suppression start?
- Are weather and fuel conditions meaningfully different across final size classes?

---

## 4. Verify Data Quality

### Checks still required on the actual dataset

The following must be verified programmatically:

- missing values per column;
- duplicate rows;
- duplicate `(year, fire_number)` combinations;
- invalid or impossible wildfire sizes;
- negative or impossible delay values;
- inconsistent chronological ordering of lifecycle timestamps;
- invalid temperature, humidity, wind, or spread-rate values;
- inconsistent categorical labels;
- rare categories;
- whether class labels A–E are all represented;
- whether candidate features have sufficient non-null coverage.

### Preliminary timing / leakage concerns

| Attribute / group | Concern |
|---|---|
| `current_size` | Final burned area; direct leakage for `size_class`. |
| BH / UC / TO / EX fields | Represent future suppression outcomes after the selected prediction point. |
| `general_cause` | May be under investigation and updated later. |
| `industry_identifier` | May depend on later cause investigation. |
| `responsible_group` | May depend on later cause investigation. |
| `activity_class` | May be finalized after investigation. |
| `true_cause` | Specific cause may only be established later. |
| `fire_start_date` | May be estimated rather than known exactly at response time. |
| `latitude` / `longitude` | May be corrected later to the confirmed ignition location. |
| `fire_number` | Identifier; useful mainly to derive forest area. |
| `fire_name` | Identifier/text label rather than a useful predictive measurement. |
| `det_agent` | Potentially high-cardinality and more specific than necessary. |
| `assesment_resource` | May be too person/role-specific for the project scope. |
| `ia_access` | Currently considered outside the chosen modeling scope. |

### Important unresolved question

`fire_fighting_start_size` is expected to be a very strong predictor because it measures the wildfire's size at the exact selected prediction point.

It is **not automatically considered leakage**, because it is available at the chosen prediction time. However, its influence should be examined carefully during exploration and evaluation to understand how much of the model's performance depends on this single feature.

### Data-quality status

- Dictionary-level leakage review: **started**
- Actual missingness analysis: **pending**
- Duplicate/identifier validation: **pending**
- Chronological consistency checks: **pending**
- Outlier validation: **pending**
- Categorical-value validation: **pending**

---

## Next Step

Begin programmatic Data Understanding on the actual CSV:

1. load the dataset;
2. print shape and data types;
3. summarize missing values;
4. inspect `size_class` distribution;
5. check `(year, fire_number)` uniqueness;
6. inspect temporal columns;
7. validate the preliminary leakage concerns;
8. produce a small focused EDA.
