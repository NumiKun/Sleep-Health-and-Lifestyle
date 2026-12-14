import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

COLUMN_MAP = {
    "Person ID": "person_id",
    "Gender": "gender",
    "Age": "age",
    "Occupation": "occupation",
    "Sleep Duration": "sleep_duration",
    "Quality of Sleep": "sleep_quality",
    "Physical Activity Level": "physical_activity",
    "Stress Level": "stress_level",
    "BMI Category": "bmi_category",
    "Blood Pressure": "blood_pressure",
}

BMI_CATEGORY_MAP = {"Normal Weight": "Normal"}

STRESS_CLASS_ORDER = ["Low", "Medium", "High"]
STRESS_BINS = [2, 4, 6, 8]

NUMERIC_FEATURES = [
    "age",
    "sleep_duration",
    "sleep_quality",
    "physical_activity",
    "systolic_bp",
    "diastolic_bp",
    "pulse_pressure",
    "mean_arterial_pressure",
    "sleep_deficit",
    "quality_per_hour",
]
CATEGORICAL_FEATURES = ["gender", "occupation", "bmi_category", "bp_stage"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def clean_data(df):
    data = df.rename(columns=COLUMN_MAP).copy()
    for column in ["gender", "occupation", "bmi_category", "blood_pressure"]:
        data[column] = data[column].astype(str).str.strip()
    data["bmi_category"] = data["bmi_category"].replace(BMI_CATEGORY_MAP)
    blood_pressure = data["blood_pressure"].str.split("/", expand=True)
    data["systolic_bp"] = pd.to_numeric(blood_pressure[0], errors="coerce")
    data["diastolic_bp"] = pd.to_numeric(blood_pressure[1], errors="coerce")
    numeric_columns = ["age", "sleep_duration", "sleep_quality", "physical_activity"]
    data[numeric_columns] = data[numeric_columns].apply(pd.to_numeric, errors="coerce")
    return data.drop(columns=["blood_pressure"])


def classify_bp_stage(systolic, diastolic):
    conditions = [
        (systolic >= 140) | (diastolic >= 90),
        (systolic >= 130) | (diastolic >= 80),
        (systolic >= 120) & (diastolic < 80),
    ]
    choices = ["Hypertension Stage 2", "Hypertension Stage 1", "Elevated"]
    return np.select(conditions, choices, default="Normal")


def engineer_features(df):
    data = df.copy()
    data["pulse_pressure"] = data["systolic_bp"] - data["diastolic_bp"]
    data["mean_arterial_pressure"] = data["diastolic_bp"] + data["pulse_pressure"] / 3
    data["sleep_deficit"] = (7.0 - data["sleep_duration"]).clip(lower=0)
    data["quality_per_hour"] = data["sleep_quality"] / data["sleep_duration"]
    data["bp_stage"] = classify_bp_stage(data["systolic_bp"], data["diastolic_bp"])
    return data


def map_stress_class(stress_level):
    return pd.cut(stress_level, bins=STRESS_BINS, labels=STRESS_CLASS_ORDER).astype(str)


def prepare_features(df):
    return engineer_features(clean_data(df))[MODEL_FEATURES]


def load_artifacts(artifact_dir):
    artifact_dir = Path(artifact_dir)
    model = joblib.load(artifact_dir / "stress_level_model.joblib")
    metadata = json.loads((artifact_dir / "model_metadata.json").read_text(encoding="utf-8"))
    return model, metadata


def predict_stress(df, artifact_dir):
    model, metadata = load_artifacts(artifact_dir)
    class_labels = metadata["class_labels"]
    probabilities = model.predict_proba(prepare_features(df))
    result = pd.DataFrame(
        probabilities,
        columns=[f"proba_{label}" for label in class_labels],
        index=df.index,
    )
    result.insert(0, "predicted_stress_class", [class_labels[i] for i in probabilities.argmax(axis=1)])
    return result
