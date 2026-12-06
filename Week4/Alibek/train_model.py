import argparse
import ast
import hashlib
import json
import platform
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import LabelEncoder, label_binarize
from xgboost import XGBClassifier

from modeling import BINARY, NOMINAL, NUMERIC, RANDOM_STATE, RAW_PREDICTORS, USED_PREDICTORS, make_pipeline


APP_DIR = Path(__file__).resolve().parent
REPOSITORY = Path(__file__).resolve().parents[2]
CLASSES = ["Dropout", "Enrolled", "Graduate"]


def dropout_ap(estimator, X, y):
    column = list(estimator.classes_).index(0)
    return average_precision_score(np.asarray(y) == 0, estimator.predict_proba(X)[:, column])


def json_value(value):
    return value.item() if isinstance(value, np.generic) else value


def saved_parameters(notebook):
    content = json.loads(notebook.read_text())
    cell = next(cell for cell in content["cells"] if cell["cell_type"] == "code"
                and "xgb_search = tune(" in "".join(cell["source"]))
    output = "\n".join("".join(item.get("text", [])) for item in cell.get("outputs", []))
    match = re.search(r"Best parameters: (\{[^\n]+\})", output)
    if match is None:
        raise ValueError("The Week 3 notebook has no executed XGBoost best parameters")
    parameters = ast.literal_eval(match.group(1))
    return {key.removeprefix("model__"): value for key, value in parameters.items()}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=json_value) + "\n")


def build(data_path, output_dir):
    np.random.seed(RANDOM_STATE)
    data = pd.read_csv(data_path, sep=";", encoding="utf-8-sig")
    data.columns = data.columns.str.strip()
    X = data[RAW_PREDICTORS].copy()
    y_raw = data["Target"].copy()
    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        X, y_raw, test_size=0.20, stratify=y_raw, random_state=RANDOM_STATE,
    )
    encoder = LabelEncoder().fit(y_train_raw)
    assert list(encoder.classes_) == CLASSES
    y_train = pd.Series(encoder.transform(y_train_raw), index=y_train_raw.index, name="Target")
    y_test = pd.Series(encoder.transform(y_test_raw), index=y_test_raw.index, name="Target")
    notebook = REPOSITORY / "Week3/Team19_Week3_Modelling.ipynb"
    parameters = saved_parameters(notebook)
    pipeline = make_pipeline(XGBClassifier(
        **parameters, random_state=RANDOM_STATE, n_jobs=1, early_stopping_rounds=None,
    ))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        pipeline, X_train, y_train, cv=cv,
        scoring={"dropout_ap": dropout_ap, "macro_f1": "f1_macro"},
        n_jobs=1, error_score="raise",
    )
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)
    predictions = pipeline.predict(X_test)
    transformed = pipeline[:-1].transform(X_test)
    metrics = {
        "cv_dropout_ap_mean": float(scores["test_dropout_ap"].mean()),
        "cv_dropout_ap_sd": float(scores["test_dropout_ap"].std(ddof=1)),
        "cv_macro_f1_mean": float(scores["test_macro_f1"].mean()),
        "cv_macro_f1_sd": float(scores["test_macro_f1"].std(ddof=1)),
        "test_dropout_ap": float(average_precision_score(y_test == 0, probabilities[:, 0])),
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "test_macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "test_mcc": float(matthews_corrcoef(y_test, predictions)),
        "test_roc_auc_ovr": float(roc_auc_score(y_test, probabilities, multi_class="ovr", average="macro")),
        "test_macro_ap": float(average_precision_score(
            label_binarize(y_test, classes=[0, 1, 2]), probabilities, average="macro",
        )),
    }
    assert X_train.shape == (3539, 28) and X_test.shape == (885, 28)
    assert transformed.shape[1] == 43
    assert np.isclose(metrics["test_dropout_ap"], 0.828182231835314, atol=1e-12, rtol=0)
    assert np.isclose(metrics["cv_dropout_ap_mean"], 0.8339312934311198, atol=1e-12, rtol=0)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "pipeline.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    loaded = joblib.load(model_path)
    reload_error = float(np.max(np.abs(loaded.predict_proba(X_test) - probabilities)))
    assert reload_error == 0
    defaults = {}
    for column in RAW_PREDICTORS:
        defaults[column] = (X_train[column].mode(dropna=True).iloc[0]
                            if column in NOMINAL + BINARY else X_train[column].median())
    metadata = {
        "schema_version": 1,
        "model_name": "XGBoost",
        "classes": CLASSES,
        "class_codes": [0, 1, 2],
        "input_columns": RAW_PREDICTORS,
        "form_columns": USED_PREDICTORS,
        "defaults": defaults,
        "category_values": {
            column: sorted(json_value(value) for value in X_train[column].dropna().unique())
            for column in NOMINAL + BINARY
        },
        "numeric_ranges": {
            column: {"min": float(X_train[column].min()), "max": float(X_train[column].max()),
                     "median": float(X_train[column].median())}
            for column in NUMERIC
        },
        "integer_columns": NOMINAL + BINARY + [
            column for column in NUMERIC if column not in [
                "Previous qualification (grade)", "Admission grade", "Curricular units 1st sem (grade)",
                "Unemployment rate", "Inflation rate", "GDP",
            ]
        ],
        "feature_names": list(transformed.columns),
        "metrics": metrics,
        "best_params": parameters,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "joblib": joblib.__version__},
        "split": {"random_state": RANDOM_STATE, "test_size": 0.20,
                  "train_rows": len(X_train), "test_rows": len(X_test), "stratified": True},
        "dataset": {"name": "Predict Students' Dropout and Academic Success",
                    "source_url": "https://archive.ics.uci.edu/dataset/697",
                    "rows": len(data), "original_predictors": data.shape[1] - 1,
                    "class_counts": {name: int((y_raw == name).sum()) for name in CLASSES}},
        "provenance": {"notebook": "Week3/Team19_Week3_Modelling.ipynb",
                       "notebook_sha256": hashlib.sha256(notebook.read_bytes()).hexdigest(),
                       "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
                       "pipeline_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest()},
        "verification": {"joblib_reload_max_probability_error": reload_error,
                         "matches_week3_cv": True, "matches_week3_holdout": True},
    }
    write_json(output_dir / "metadata.json", metadata)
    example_ids = [2253, 2117]
    example_labels = ["Low first-semester progress", "Strong first semester, later dropout"]
    for code, label in [(2, "Graduate example"), (1, "Enrolled example")]:
        positions = np.flatnonzero((y_test.to_numpy() == code) & (predictions == code))
        position = positions[np.argmax(probabilities[positions, code])]
        example_ids.append(int(X_test.index[position]))
        example_labels.append(label)
    assert y_test.loc[2253] == 0 and predictions[X_test.index.get_loc(2253)] == 0
    assert y_test.loc[2117] == 0 and predictions[X_test.index.get_loc(2117)] == 2
    examples = []
    for row_id, label in zip(example_ids, example_labels):
        position = X_test.index.get_loc(row_id)
        examples.append({
            "id": str(row_id),
            "label": label,
            "values": {column: json_value(X_test.loc[row_id, column]) for column in RAW_PREDICTORS},
            "true_class": CLASSES[int(y_test.loc[row_id])],
            "probabilities": {name: float(probabilities[position, code]) for code, name in enumerate(CLASSES)},
        })
    write_json(output_dir / "examples.json", examples)
    sample_path = APP_DIR / "data/sample_students.csv"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample = X_test.loc[example_ids, USED_PREDICTORS].copy()
    sample.insert(0, "student_id", example_ids)
    sample.to_csv(sample_path, index=False)
    print(json.dumps({"pipeline": str(model_path), "selected_features": transformed.shape[1],
                      "metrics": metrics, "reload_max_error": reload_error,
                      "example_ids": example_ids}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=REPOSITORY / "data.csv")
    parser.add_argument("--output-dir", type=Path, default=APP_DIR / "artifacts")
    args = parser.parse_args()
    build(args.data.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
