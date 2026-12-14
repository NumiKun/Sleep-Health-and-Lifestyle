# Sleep Health and Lifestyle: Stress Level Classification

An end-to-end machine learning project that classifies individual stress levels (`Low`, `Medium`, `High`) from demographic, sleep, lifestyle, and cardiovascular indicators. Built with a strict leakage-aware validation design, automated Bayesian hyperparameter tuning, model interpretability, and a reusable production inference module.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset and Data Quality Findings](#dataset-and-data-quality-findings)
3. [Problem Framing](#problem-framing)
4. [Feature Engineering](#feature-engineering)
5. [Validation Strategy and Leakage Prevention](#validation-strategy-and-leakage-prevention)
6. [Model Benchmarking and Selection](#model-benchmarking-and-selection)
7. [Evaluation Results](#evaluation-results)
8. [Model Interpretability](#model-interpretability)
9. [Repository Structure](#repository-structure)
10. [Installation and Usage](#installation-and-usage)
11. [Limitations](#limitations)
12. [License and Attribution](#license-and-attribution)

---

## Project Overview

Chronic stress is closely linked to sleep deprivation, occupational workload, and elevated blood pressure. Using the *Sleep Health and Lifestyle* dataset, this project builds a classification pipeline capable of stratifying individuals into actionable stress tiers while avoiding common pitfalls found in small tabular datasets.

### Engineering Highlights

- **Leakage-free grouped splitting:** 70.9% of records in the dataset share identical feature profiles. All train/test splits, cross-validation folds, and learning curves use `StratifiedGroupKFold` grouped by unique feature profiles so identical profiles never leak across training and evaluation sets.
- **Training-serving consistency:** Data cleaning and feature engineering live in a standalone Python module (`Model/stress_model_artifacts/stress_inference.py`) imported directly by the training notebook and shipped alongside the serialized pipeline.
- **Broad algorithm benchmark:** Ten estimators spanning linear, distance-based, kernel, bagging, and gradient boosting families (scikit-learn, XGBoost, LightGBM, CatBoost) are benchmarked under identical folds.
- **Unbiased model selection:** Top model families are tuned with Optuna (Tree-structured Parzen Estimator) and re-evaluated across multiple unseen random seeds against a soft-voting ensemble before touching the hold-out test set.
- **Explainable predictions:** Global and class-level feature attributions are analyzed using both SHAP values and hold-out permutation importance.

---

## Dataset and Data Quality Findings

### Dataset Source

The dataset used in this project originates from the **Sleep Health and Lifestyle Dataset** published on Kaggle:

- **Source URL:** [Sleep Health and Lifestyle Dataset on Kaggle](https://www.kaggle.com/datasets/srisyra02/sleep-health-and-lifestyle-dataset)
- **Local File:** `Dataset/Sleep_health_and_lifestyle_dataset.csv`
- **Size and Completeness:** **374 rows**, **10 columns**, and **0 missing values**

The dataset captures sleep habits, daily physical activity, subjective stress levels, occupational demographics, Body Mass Index (BMI) categories, and blood pressure measurements across working adults aged 27 to 59. Note that this specific version of the dataset contains 10 attributes (excluding heart rate, daily step count, and diagnosed sleep disorder labels found in some extended variants), making **Stress Level** a natural primary target for supervised classification.

### Schema Overview

| Column | Type | Description | Range / Categories |
|---|---|---|---|
| `Person ID` | Integer | Surrogate row identifier (dropped before modeling) | 1 - 374 |
| `Gender` | Categorical | Biological sex | `Male` (189), `Female` (185) |
| `Age` | Integer | Age in years | 27 - 59 (mean: 42.18) |
| `Occupation` | Categorical | Current profession | 11 categories (`Nurse`, `Doctor`, `Engineer`, etc.) |
| `Sleep Duration` | Float | Average daily sleep in hours | 5.8 - 8.5 (mean: 7.13) |
| `Quality of Sleep` | Integer | Subjective sleep quality score | 4 - 9 (mean: 7.31) |
| `Physical Activity Level` | Integer | Daily physical activity (minutes/score) | 30 - 90 (mean: 59.17) |
| `Stress Level` | Integer | Subjective stress score (raw target) | 3 - 8 (mean: 5.39) |
| `BMI Category` | Categorical | Body Mass Index classification | `Normal`, `Normal Weight`, `Overweight`, `Obese` |
| `Blood Pressure` | String | Systolic/Diastolic reading in mmHg | 25 unique strings (e.g., `"126/83"`) |

### Key Audit Findings Addressed in the Pipeline

1. **Profile duplication:** Excluding `Person ID`, only **109 unique profiles** exist among the 374 rows (with zero conflicting stress labels per profile). Random row splitting causes severe data leakage.
2. **Inconsistent category naming:** `Normal` (195 rows) and `Normal Weight` (21 rows) in `BMI Category` represent the same category and are harmonized into `Normal` (216 rows).
3. **Composite text field:** `Blood Pressure` is parsed into numeric `systolic_bp` and `diastolic_bp` columns.
4. **Rare occupational categories:** Four professions (`Software Engineer`, `Scientist`, `Sales Representative`, `Manager`) have fewer than five rows each and are pooled via `OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist")`, which also handles unseen occupations safely during inference.

---

## Problem Framing

Predicting six granular integer scores (`3` through `8`) from 109 unique profiles introduces unnecessary variance without clear operational benefit. The raw `Stress Level` score is therefore grouped into three balanced, clinically interpretable tiers:

| Stress Class | Raw Score Range | Rows | Share | Operational Meaning |
|---|---|---|---|---|
| `Low` | 3 - 4 | 141 | 37.7% | Healthy baseline stress level |
| `Medium` | 5 - 6 | 113 | 30.2% | Moderate stress; candidate for monitoring |
| `High` | 7 - 8 | 120 | 32.1% | Elevated stress; priority for lifestyle intervention |

![Target Distribution](Model/stress_model_artifacts/figures/target_distribution.png)

---

## Feature Engineering

In addition to cleaned base attributes, five domain-informed features are derived prior to encoding and scaling (producing 14 input features and 27 transformed features after preprocessing):

| Engineered Feature | Formula / Rule | Rationale |
|---|---|---|
| `pulse_pressure` | `systolic_bp - diastolic_bp` | Proxy for arterial stiffness and pulsatile cardiovascular load |
| `mean_arterial_pressure` | `diastolic_bp + pulse_pressure / 3` | Average arterial perfusion pressure across a cardiac cycle |
| `sleep_deficit` | `max(0, 7.0 - sleep_duration)` | Shortfall below the standard 7-hour adult sleep recommendation |
| `quality_per_hour` | `sleep_quality / sleep_duration` | Sleep efficiency ratio distinguishing short restorative sleep from long poor-quality sleep |
| `bp_stage` | ACC/AHA blood pressure thresholds | Categorizes readings into `Normal`, `Elevated`, `Hypertension Stage 1`, and `Hypertension Stage 2` |

---

## Validation Strategy and Leakage Prevention

Every unique combination of predictor values is assigned a `profile_id`. An untouched **20% grouped hold-out test set** (75 rows across 21 unique profiles) is separated upfront using `StratifiedGroupKFold`, leaving 299 rows across 88 unique profiles for model development with **zero profile overlap** between train and test sets.

To quantify why grouped validation is required, the final model architecture was compared under naive row-level cross-validation versus profile-grouped cross-validation across the full dataset:

| Validation Strategy | Mean Macro F1 | Std Macro F1 | Mean Accuracy |
|---|---|---|---|
| Naive `StratifiedKFold` (leaky) | 0.9696 | 0.0182 | 0.9706 |
| Grouped `StratifiedGroupKFold` (honest) | 0.9507 | 0.0211 | 0.9518 |

Naive splitting inflates Macro F1 by **+0.0189** because duplicated profiles appear simultaneously in training and validation folds.

---

## Model Benchmarking and Selection

### 1. Baseline and 10-Model Benchmark (Grouped 5-Fold CV on Training Set)

| Rank | Model | CV Macro F1 | CV Macro F1 Std | CV Balanced Acc | CV ROC-AUC (OvR) | CV Log Loss | Train Macro F1 |
|---|---|---|---|---|---|---|---|
| 1 | Logistic Regression | 0.9360 | 0.0329 | 0.9358 | 0.9757 | 0.2590 | 0.9787 |
| 2 | XGBoost | 0.9269 | 0.0630 | 0.9241 | 0.9746 | 0.2998 | 1.0000 |
| 3 | Support Vector Machine (RBF) | 0.9205 | 0.0490 | 0.9186 | 0.9760 | 0.2401 | 0.9780 |
| 4 | K-Nearest Neighbors | 0.9115 | 0.0708 | 0.9097 | 0.9536 | 1.7624 | 0.9572 |
| 5 | CatBoost | 0.8906 | 0.1120 | 0.8905 | 0.9879 | 0.2402 | 1.0000 |
| 6 | Extra Trees | 0.8857 | 0.1467 | 0.8894 | 0.9814 | 0.1925 | 1.0000 |
| 7 | Gradient Boosting | 0.8750 | 0.1477 | 0.8835 | 0.9696 | 0.6245 | 1.0000 |
| 8 | Random Forest | 0.8682 | 0.1327 | 0.8702 | 0.9869 | 0.1972 | 1.0000 |
| 9 | LightGBM | 0.8603 | 0.1408 | 0.8691 | 0.9713 | 0.7732 | 1.0000 |
| 10 | Dummy (Most Frequent) | 0.1828 | 0.0024 | 0.3333 | 0.5000 | 22.4224 | 0.1828 |

![Model Benchmark](Model/stress_model_artifacts/figures/model_benchmark.png)

With ~88 unique training profiles, smooth margin-based and regularized models generalize substantially better than unregularized tree ensembles, which memorize profile-specific splits (`1.0000` training Macro F1 vs `0.86 - 0.89` validation Macro F1).

### 2. Hyperparameter Optimization and Multi-Seed Final Selection

The top three diverse model families (**Logistic Regression**, **XGBoost**, and **Support Vector Machine**) were tuned over 50 Optuna TPE trials each, using log loss as a tie-breaker. To mitigate hyperparameter selection bias, all tuned candidates plus a **Soft Voting Ensemble** were re-evaluated using 5-fold `StratifiedGroupKFold` across three fresh random seeds (`7`, `2024`, `31415`):

| Candidate | Repeated Grouped CV Macro F1 | Std Across Seeds | CV Accuracy | CV ROC-AUC (OvR) | CV Log Loss |
|---|---|---|---|---|---|
| **Support Vector Machine (Tuned)** | **0.9350** | **0.0056** | **0.9376** | 0.9888 | **0.2034** |
| Soft Voting Ensemble | 0.9248 | 0.0072 | 0.9277 | **0.9889** | 0.2471 |
| Logistic Regression (Tuned) | 0.9089 | 0.0201 | 0.9131 | 0.9750 | 0.2748 |
| XGBoost (Tuned) | 0.8722 | 0.0277 | 0.8784 | 0.9717 | 0.3542 |

**Selected Model:** Tuned RBF Support Vector Machine (`C = 2.7495`, `gamma = 0.1970`, `class_weight = "balanced"`).

---

## Evaluation Results

Evaluated once on the untouched grouped hold-out test set (75 rows, 21 unique profiles):

| Metric | Repeated Grouped CV | Hold-Out Test Set |
|---|---|---|
| Macro F1 (Primary) | 0.9350 | **0.9602** |
| Weighted F1 | - | **0.9606** |
| Accuracy | 0.9376 | **0.9600** |
| Balanced Accuracy | 0.9341 | **0.9623** |
| One-vs-Rest ROC-AUC (Macro) | 0.9888 | **0.9984** |
| Quadratic Weighted Kappa | - | **0.9702** |
| Matthews Correlation Coefficient | - | **0.9417** |
| Log Loss | 0.2034 | **0.1079** |

### Per-Class Hold-Out Performance

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `Low` | 1.0000 | 0.9286 | 0.9630 | 28 |
| `Medium` | 0.8846 | 1.0000 | 0.9388 | 23 |
| `High` | 1.0000 | 0.9583 | 0.9787 | 24 |

![Hold-Out Confusion Matrix](Model/stress_model_artifacts/figures/test_confusion_matrix.png)

### Error Analysis Summary

- Only **3 out of 75** hold-out rows (4.0%) were misclassified.
- **0 severe errors:** The model never confused `Low` stress with `High` stress; all 3 errors occurred between adjacent tiers (`Low` vs `Medium` or `High` vs `Medium`), reflected in the high Quadratic Weighted Kappa of `0.9702`.
- **Well-separated confidence:** Correct predictions averaged `0.967` maximum class probability versus `0.686` on misclassified rows, allowing uncertain boundary predictions to be flagged via a simple probability threshold.

After hold-out evaluation, the selected pipeline was refitted on all 374 rows (109 unique profiles) and exported as the final production artifact (`stress_level_model.joblib`).

---

## Model Interpretability

Both **SHAP** (global & class-wise probability contributions) and **Permutation Importance** (drop in hold-out Macro F1 when shuffling individual raw inputs) were computed:

- **Sleep drives `High` stress predictions:** In SHAP analysis, `sleep_deficit` is the single strongest feature overall (mean `|SHAP|` sum `0.1742`), followed closely by `pulse_pressure` (`0.1311`), `systolic_bp` (`0.1301`), `sleep_quality` (`0.1248`), `mean_arterial_pressure` (`0.1129`), `physical_activity` (`0.1103`), and `sleep_duration` (`0.1055`).
- **Cardiovascular load separates `Low` and `Medium` tiers:** Blood pressure features (`pulse_pressure`, `systolic_bp`, `mean_arterial_pressure`) contribute most strongly when distinguishing `Low` from `Medium` stress.
- **Why permutation importance ranks blood pressure above sleep:** Sleep behavior is represented by four correlated features (`sleep_duration`, `sleep_quality`, `sleep_deficit`, `quality_per_hour`). Permuting one sleep feature leaves the remaining three intact, whereas cardiovascular features carry less redundant signal in the RBF kernel space.

![SHAP Global Importance](Model/stress_model_artifacts/figures/shap_global_importance.png)

---

## Repository Structure

```text
Sleep-Health-and-Lifestyle/
|-- Dataset/
|   `-- Sleep_health_and_lifestyle_dataset.csv       # Raw dataset (374 rows, 10 columns)
|-- Model/
|   |-- stress_level_classification.ipynb            # Executed end-to-end training & analysis notebook
|   `-- stress_model_artifacts/                      # Saved model knowledge & production artifacts
|       |-- figures/                                 # Exported EDA, benchmark, ROC, and SHAP plots (12 PNGs)
|       |-- stress_level_model.joblib                # Serialized production scikit-learn Pipeline
|       |-- stress_inference.py                      # Reusable cleaning, feature engineering, & inference module
|       |-- model_metadata.json                      # Schema, hyperparameters, metrics, and library versions
|       |-- model_card.md                            # Human-readable model card documentation
|       |-- feature_significance_tests.csv           # Kruskal-Wallis & Chi-square effect sizes
|       |-- model_benchmark_cv.csv                   # 10-model grouped CV benchmark results
|       |-- optuna_trials_*.csv                      # Full Optuna hyperparameter search logs
|       |-- final_model_selection_cv.csv             # Multi-seed selection comparison
|       |-- leakage_impact_analysis.csv              # Naive vs grouped CV comparison
|       |-- test_classification_report.csv           # Per-class hold-out metrics
|       |-- test_predictions.csv                     # Row-level hold-out predictions and probabilities
|       |-- permutation_importance.csv               # Hold-out permutation importance table
|       `-- shap_mean_abs_importance.csv             # Mean absolute SHAP values per stress class
|-- .gitignore
|-- LICENSE
`-- README.md
```

---

## Installation and Usage

### 1. Install Dependencies

Python 3.10+ is recommended. Install the required packages:

```bash
pip install pandas numpy scipy scikit-learn xgboost lightgbm catboost optuna shap matplotlib seaborn joblib jupyter
```

### 2. Explore or Re-run the Notebook

Open `Model/stress_level_classification.ipynb` in VS Code or JupyterLab. The notebook automatically locates the project root directory and saves all generated outputs into `Model/stress_model_artifacts/`.

### 3. Run Inference on New Records

Use `stress_inference.py` to clean raw input data, engineer features, and generate stress class predictions along with calibrated class probabilities:

```python
import sys
from pathlib import Path
import pandas as pd

artifact_dir = Path("Model/stress_model_artifacts")
sys.path.insert(0, str(artifact_dir))

from stress_inference import predict_stress

new_records = pd.DataFrame([
    {
        "Gender": "Female",
        "Age": 34,
        "Occupation": "Data Analyst",
        "Sleep Duration": 5.9,
        "Quality of Sleep": 4,
        "Physical Activity Level": 30,
        "BMI Category": "Overweight",
        "Blood Pressure": "135/88",
    },
    {
        "Gender": "Male",
        "Age": 45,
        "Occupation": "Engineer",
        "Sleep Duration": 8.1,
        "Quality of Sleep": 9,
        "Physical Activity Level": 75,
        "BMI Category": "Normal Weight",
        "Blood Pressure": "118/76",
    },
])

predictions = predict_stress(new_records, artifact_dir)
print(predictions)
```

Example output:

```text
  predicted_stress_class  proba_Low  proba_Medium  proba_High
0                   High     0.0088        0.0113      0.9799
1                    Low     0.6331        0.3410      0.0259
```

---

## Limitations

- **Effective sample size:** Although the CSV contains 374 records, it represents 109 distinct profiles. Metrics on new populations may vary more widely than large-scale clinical benchmarks.
- **Occupational confounding:** Certain professions in this dataset cluster heavily within specific stress levels due to survey sampling structure and may not generalize across organizations or countries.
- **Observational scope:** Feature attributions capture statistical associations rather than causal relationships.
- **Non-clinical use:** This model is built for educational, analytical, and wellness-screening purposes and must not be used for medical diagnosis.

---

## License and Attribution

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for full details.

If you use, adapt, or redistribute any part of the code, pipeline, or documentation from this repository, you must retain the copyright notice and attribute the original source:

> NumiKun (2026). *Sleep Health and Lifestyle: Stress Level Classification*. GitHub Repository: https://github.com/NumiKun/Sleep-Health-and-Lifestyle

### Dataset Credit

- *Sleep Health and Lifestyle Dataset*, retrieved from Kaggle: https://www.kaggle.com/datasets/srisyra02/sleep-health-and-lifestyle-dataset

