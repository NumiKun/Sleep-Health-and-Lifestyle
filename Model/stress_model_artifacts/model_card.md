# Model Card - Stress Level Classifier

## Overview
- **Selected algorithm**: Support Vector Machine (Tuned)
- **Task**: multiclass classification of stress into Low (3-4), Medium (5-6), and High (7-8)
- **Created**: 2026-12-14T14:22:22
- **Training data**: Sleep Health and Lifestyle dataset, 374 rows, 109 unique profiles

## Inputs
Raw columns required: Gender, Age, Occupation, Sleep Duration, Quality of Sleep, Physical Activity Level, BMI Category, Blood Pressure.
Cleaning and feature engineering are applied by `stress_inference.prepare_features`.

## Validation Strategy
StratifiedGroupKFold grouped by identical feature profiles to prevent leakage from duplicated records.
A 20% grouped hold-out set was used for the final unbiased evaluation.

## Performance
| Metric | Cross-validation | Hold-out test |
|---|---|---|
| accuracy | 0.9376 | 0.9600 |
| balanced_accuracy | 0.9341 | 0.9623 |
| f1_macro | 0.9350 | 0.9602 |
| roc_auc_ovr_macro | 0.9888 | 0.9984 |
| log_loss | 0.2034 | 0.1079 |

Additional hold-out metrics: MCC = 0.9417, Quadratic Weighted Kappa = 0.9702.

Naive (leaky) cross-validation macro F1: 0.9696 versus grouped macro F1: 0.9507.

## Most Important Features (permutation importance on hold-out)
1. `pulse_pressure` (0.1642)
2. `systolic_bp` (0.1486)
3. `mean_arterial_pressure` (0.0588)
4. `diastolic_bp` (0.0540)
5. `sleep_deficit` (0.0192)
6. `bmi_category` (0.0132)
7. `sleep_duration` (0.0080)
8. `age` (0.0072)

## Tuned Hyperparameters
- **Logistic Regression**: `{"C": 0.4203541020039587, "class_weight": null}`
- **XGBoost**: `{"n_estimators": 450, "learning_rate": 0.06183623678592092, "max_depth": 4, "subsample": 0.6024396946720896, "colsample_bytree": 0.5437673072094905, "min_child_weight": 2.401498101728554, "gamma": 3.537632742757035, "reg_lambda": 1.6337344765300277, "reg_alpha": 0.0011538552637920334}`
- **Support Vector Machine**: `{"C": 2.749497302151374, "gamma": 0.19701174085167117, "class_weight": "balanced"}`

## Usage
```python
import pandas as pd
from stress_inference import predict_stress

new_data = pd.read_csv("new_people.csv")
predictions = predict_stress(new_data, "Model/stress_model_artifacts")
```

## Limitations
- Small dataset with heavy duplication, so performance estimates carry wide uncertainty.
- Occupation is partly confounded with stress through sampling and may not transfer to other populations.
- The data is observational: feature effects describe associations, not causal relationships.
- Not a clinical diagnostic tool. Predictions should support, not replace, professional assessment.
