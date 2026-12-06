import json
from collections.abc import Mapping
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

import modeling


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
PREDICTION_COLUMNS = ["Prediction", "P(Dropout)", "P(Enrolled)", "P(Graduate)"]
COUNT_COLUMNS = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (without evaluations)",
]
BINARY_COLUMNS = ["Displaced", "Gender", "Scholarship holder"]
FEATURE_LABELS = {
    "Application order": "Application preference order",
    "Application mode": "Application route",
    "Previous qualification": "Previous qualification",
    "Previous qualification (grade)": "Previous qualification grade",
    "Admission grade": "Admission grade",
    "Age at enrollment": "Age at enrolment",
    "Curricular units 1st sem (credited)": "Credited first-semester units",
    "Curricular units 1st sem (enrolled)": "Enrolled first-semester units",
    "Curricular units 1st sem (evaluations)": "First-semester evaluations",
    "Curricular units 1st sem (approved)": "Passed first-semester units",
    "Curricular units 1st sem (grade)": "First-semester grade",
    "Curricular units 1st sem (without evaluations)": "Units without evaluation",
    "ratio_approved_1st": "Passed / enrolled units",
    "ratio_without_eval_1st": "Without evaluation / enrolled",
    "zero_enrolled_1st": "No first-semester enrolments",
    "Mother's qualification": "Mother's qualification",
    "Father's qualification": "Father's qualification",
    "Mother's occupation": "Mother's occupation",
    "Father's occupation": "Father's occupation",
}


def load_artifacts():
    paths = [ARTIFACTS / name for name in ["pipeline.joblib", "metadata.json", "examples.json"]]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("The trained model artifacts have not been exported.")
    pipeline = joblib.load(paths[0])
    metadata = json.loads(paths[1].read_text())
    examples = json.loads(paths[2].read_text())
    dictionary_path = ARTIFACTS.parent / "data/feature_dictionary.json"
    if dictionary_path.is_file():
        variables = json.loads(dictionary_path.read_text())["variables"]
        metadata["category_labels"] = {name: value.get("labels", {}) for name, value in variables.items()}
    if metadata["classes"] != ["Dropout", "Enrolled", "Graduate"]:
        raise ValueError("The model class order does not match the application.")
    if list(pipeline.classes_) != [0, 1, 2]:
        raise ValueError("The fitted model does not use the expected encoded classes.")
    if metadata["input_columns"] != modeling.RAW_PREDICTORS:
        raise ValueError("The exported model input schema does not match the Pipeline.")
    return pipeline, metadata, examples


def prepare_input(frame, metadata):
    if isinstance(frame, Mapping):
        frame = pd.DataFrame([frame])
    elif not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    else:
        frame = frame.copy()
    if frame.empty:
        raise ValueError("Add at least one student before predicting.")
    frame.columns = [str(column).strip().lstrip("\ufeff").strip() for column in frame.columns]
    if frame.columns.duplicated().any():
        raise ValueError("Column names must be unique after removing whitespace.")
    missing = [column for column in metadata["form_columns"] if column not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    prepared = pd.DataFrame(index=frame.index)
    for column in metadata["form_columns"]:
        raw = frame[column]
        converted = pd.to_numeric(raw, errors="coerce")
        values = converted.to_numpy(dtype=float, na_value=np.nan)
        blank = raw.isna() | raw.astype(str).str.strip().eq("")
        if (np.isnan(values) & ~blank.to_numpy()).any():
            raise ValueError(f"{column}: enter numeric values or leave cells blank.")
        if np.isinf(values).any():
            raise ValueError(f"{column}: values must be finite.")
        prepared[column] = values
    for column in metadata["input_columns"]:
        if column not in prepared:
            prepared[column] = metadata["defaults"][column]
    for column in COUNT_COLUMNS:
        values = prepared[column].dropna()
        if ((values < 0) | (values != np.floor(values))).any():
            raise ValueError(f"{column}: unit counts must be non-negative whole numbers.")
    for column in metadata.get("category_values", {}):
        if column not in metadata["form_columns"]:
            continue
        values = prepared[column].dropna()
        if (values != np.floor(values)).any():
            raise ValueError(f"{column}: category codes must be whole numbers.")
    for column in BINARY_COLUMNS:
        if not prepared[column].dropna().isin([0, 1]).all():
            raise ValueError(f"{column}: use 0 or 1.")
    enrolled = prepared["Curricular units 1st sem (enrolled)"]
    for column in [COUNT_COLUMNS[0], COUNT_COLUMNS[3], COUNT_COLUMNS[4]]:
        if (prepared[column] > enrolled).any():
            raise ValueError(f"{column}: cannot exceed enrolled first-semester units.")
    for column, maximum in [("Age at enrollment", 120), ("Application order", 9)]:
        values = prepared[column].dropna()
        if ((values < 0) | (values > maximum) | (values != np.floor(values))).any():
            raise ValueError(f"{column}: use whole numbers between 0 and {maximum}.")
    for column, maximum in [
        ("Curricular units 1st sem (grade)", 20),
        ("Admission grade", 200),
        ("Previous qualification (grade)", 200),
    ]:
        values = prepared[column].dropna()
        if ((values < 0) | (values > maximum)).any():
            raise ValueError(f"{column}: use a value between 0 and {maximum}.")
    return prepared[metadata["input_columns"]]


def predict_students(frame, pipeline, metadata):
    prepared = prepare_input(frame, metadata)
    probabilities = pipeline.predict_proba(prepared)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
        raise RuntimeError("The model returned invalid class probabilities.")
    predictions = pipeline.predict(prepared).astype(int)
    result = pd.DataFrame(index=prepared.index)
    result["Prediction"] = [metadata["classes"][code] for code in predictions]
    for index, name in enumerate(metadata["classes"]):
        result[f"P({name})"] = probabilities[:, index]
    return result[PREDICTION_COLUMNS]


def readable_feature_name(name, metadata):
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    for column in sorted(metadata.get("category_values", {}), key=len, reverse=True):
        if name.startswith(column + "_"):
            category = name[len(column) + 1:]
            if category == "infrequent_sklearn":
                category = "other categories"
            else:
                category = metadata.get("category_labels", {}).get(column, {}).get(category, category)
            return FEATURE_LABELS.get(column, column) + ": " + category
    return name


def explain_student(frame, pipeline, metadata):
    prepared = prepare_input(frame, metadata)
    if len(prepared) != 1:
        raise ValueError("Choose one student for a SHAP explanation.")
    transformed = pipeline[:-1].transform(prepared)
    explanation = shap.TreeExplainer(pipeline.named_steps["model"])(transformed)
    dropout = metadata["classes"].index("Dropout")
    local = explanation[0, :, dropout] if explanation.values.ndim == 3 else explanation[0]
    engineered = pipeline.named_steps["features"].transform(prepared)
    imputed = {}
    for name, transformer, columns in pipeline.named_steps["preprocess"].transformers_:
        if name == "remainder":
            continue
        imputer = transformer.named_steps["impute"] if hasattr(transformer, "named_steps") else transformer
        imputed.update(zip(columns, imputer.statistics_))
    display_values = []
    for name in transformed.columns:
        if name in engineered.columns:
            value = engineered.iloc[0][name]
            display_values.append(imputed.get(name, value) if pd.isna(value) else value)
        else:
            display_values.append(transformed.iloc[0][name])
    return shap.Explanation(
        values=np.asarray(local.values),
        base_values=float(np.asarray(local.base_values)),
        data=np.asarray(display_values),
        feature_names=[readable_feature_name(name, metadata) for name in transformed.columns],
    )
