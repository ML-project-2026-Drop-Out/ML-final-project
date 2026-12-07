import csv
import hashlib
import io
import json
import logging
import os
import tempfile
import threading
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "team19-matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from prediction import FEATURE_LABELS, PREDICTION_COLUMNS, explain_student, load_artifacts, predict_students


APP_DIR = Path(__file__).resolve().parent
REPOSITORY = "https://github.com/ML-project-2026-Drop-Out/ML-final-project"
MAX_ROWS = 1000
GROUPS = {
    "First-semester progress": [
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 1st sem (credited)",
        "Curricular units 1st sem (evaluations)",
        "Curricular units 1st sem (without evaluations)",
    ],
    "Admission details": [
        "Course", "Application mode", "Application order", "Previous qualification",
        "Previous qualification (grade)", "Admission grade",
    ],
    "Student background": [
        "Age at enrollment", "Marital status", "Gender", "Displaced", "Scholarship holder",
        "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation",
    ],
    "Economic context": ["Unemployment rate", "Inflation rate", "GDP"],
}


@st.cache_resource
def resources(revision):
    return load_artifacts()


@st.cache_resource
def chart_lock():
    return threading.Lock()


@st.cache_data
def dictionary():
    return json.loads((APP_DIR / "data/feature_dictionary.json").read_text())["variables"]


def reset_profile():
    selected = st.session_state.get("profile_choice", "custom")
    example = next((item for item in examples if item["id"] == selected), None)
    values = example["values"] if example else metadata["defaults"]
    st.session_state["draft"] = {name: values[name] for name in metadata["form_columns"]}
    st.session_state["chosen_profile"] = selected
    for name, value in st.session_state["draft"].items():
        st.session_state["field_" + name] = int(value) if name in metadata["integer_columns"] else float(value)
    st.session_state.pop("single_result", None)


def category_label(name, value):
    labels = dictionary().get(name, {}).get("labels", {})
    return labels.get(str(int(value)), f"Code {int(value)}")


def field(name):
    key = "field_" + name
    if key not in st.session_state:
        value = st.session_state["draft"][name]
        st.session_state[key] = int(value) if name in metadata["integer_columns"] else float(value)
    label = FEATURE_LABELS.get(name, name)
    if name in metadata["category_values"]:
        options = sorted(set(metadata["category_values"][name] + [int(st.session_state[key])]))
        return st.selectbox(label, options, format_func=lambda value: category_label(name, value), key=key)
    if name in metadata["integer_columns"]:
        maximum = 9 if name == "Application order" else 120 if name == "Age at enrollment" else None
        return st.number_input(label, min_value=0, max_value=maximum, step=1, key=key)
    if name in ["Admission grade", "Previous qualification (grade)"]:
        return st.number_input(label, min_value=0.0, max_value=200.0, step=0.1, format="%.2f", key=key)
    if name == "Curricular units 1st sem (grade)":
        return st.number_input(label, min_value=0.0, max_value=20.0, step=0.1, format="%.2f", key=key)
    minimum = 0.0 if name == "Unemployment rate" else None
    return st.number_input(label, min_value=minimum, step=0.1, format="%.2f", key=key)


def probability_summary(result):
    st.caption("PREDICTED OUTCOME")
    st.subheader(result["Prediction"])
    for name in metadata["classes"]:
        probability = float(result[f"P({name})"])
        st.progress(probability, text=f"{name} · {probability:.1%}")


def waterfall(explanation):
    st.subheader("Why this Dropout score?")
    st.caption("Red effects raise the Dropout score; blue effects lower it. The effects use the model's raw score scale, not percentage points.")
    with chart_lock():
        shap.plots.waterfall(explanation, max_display=10, show=False)
        figure = plt.gcf()
        figure.set_size_inches(10, 6)
        st.pyplot(figure)
        plt.close(figure)


def single_student():
    if "draft" not in st.session_state:
        st.session_state["profile_choice"] = examples[0]["id"]
        reset_profile()
    if "profile_choice" not in st.session_state:
        st.session_state["profile_choice"] = st.session_state.get("chosen_profile", "custom")
    names = {item["id"]: item["label"] for item in examples}
    names["custom"] = "Custom profile — start with typical values"
    st.selectbox("Start with a profile", list(names), format_func=names.get,
                 key="profile_choice", on_change=reset_profile)
    st.caption("Examples come from the held-out UCI data. Edit any value before predicting.")
    controls, output = st.columns([1.3, 1], gap="large")
    with controls:
        with st.form("student_form"):
            values = {}
            for group, columns in GROUPS.items():
                with st.expander(group, expanded=group == "First-semester progress"):
                    pair = st.columns(2)
                    for i, name in enumerate(columns):
                        with pair[i % 2]:
                            values[name] = field(name)
            submitted = st.form_submit_button("Predict outcome", type="primary", width="stretch")
        if submitted:
            try:
                frame = pd.DataFrame([values])
                with st.spinner("Calculating prediction and explanation..."):
                    result = predict_students(frame, pipeline, metadata).iloc[0]
                    explanation = explain_student(frame, pipeline, metadata)
                st.session_state["draft"] = values.copy()
                reference = next((item for item in examples
                                  if all(values[name] == item["values"][name] for name in values)), None)
                st.session_state["single_result"] = {
                    "result": result, "explanation": explanation, "values": values,
                    "reference": reference,
                }
            except ValueError as error:
                st.session_state.pop("single_result", None)
                st.error(str(error))
    with output:
        with st.container(border=True):
            stored = st.session_state.get("single_result")
            if stored:
                probability_summary(stored["result"])
                if stored["reference"]:
                    reference = stored["reference"]
                    st.caption(f"Dataset record {reference['id']} · recorded outcome: {reference['true_class']}")
            else:
                st.subheader("Explore a student profile")
                st.write("Enter first-semester progress and check the remaining details. Select Predict outcome to see the three class probabilities.")
            st.caption("Research prototype for understanding student outcomes. A prediction is not a diagnosis or a basis for penalising a student.")
    stored = st.session_state.get("single_result")
    if stored:
        waterfall(stored["explanation"])
        with st.expander("Input used for this prediction"):
            details = [{"Feature": FEATURE_LABELS.get(name, name),
                        "Value": category_label(name, value) if name in metadata["category_values"] else str(value)}
                       for name, value in stored["values"].items()]
            st.dataframe(pd.DataFrame(details), hide_index=True, width="stretch")


def read_csv(content):
    if len(content) > 5 * 1024 * 1024:
        raise ValueError("The CSV must be smaller than 5 MB.")
    text = content.decode("utf-8-sig")
    if not text.strip():
        raise ValueError("The CSV is empty.")
    delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t").delimiter
    header = next(csv.reader(io.StringIO(text), delimiter=delimiter))
    normalised = [name.strip() for name in header]
    if len(set(normalised)) != len(normalised):
        raise ValueError("CSV column names must be unique.")
    frame = pd.read_csv(io.StringIO(text), sep=delimiter, header=0, names=normalised,
                        dtype={"student_id": "string"}, nrows=MAX_ROWS + 1)
    frame.columns = frame.columns.str.strip()
    if len(frame) > MAX_ROWS:
        raise ValueError(f"Use at most {MAX_ROWS:,} students per upload.")
    return frame


def batch_students():
    st.subheader("Predict a group of students")
    st.write("Upload a comma- or semicolon-separated CSV with the same feature columns as the sample. Blank values are filled by the trained model.")
    st.download_button("Download sample CSV", (APP_DIR / "data/sample_students.csv").read_bytes(),
                       file_name="sample_students.csv", mime="text/csv", key="sample_csv", on_click="ignore")
    uploaded = st.file_uploader("Student CSV — up to 1,000 rows and 5 MB", type=["csv"])
    if uploaded is None:
        st.session_state.pop("batch_result", None)
        return
    content = uploaded.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    if st.session_state.get("upload_digest") != digest:
        st.session_state["upload_digest"] = digest
        st.session_state.pop("batch_result", None)
        st.session_state.pop("batch_row", None)
    if st.button("Predict CSV", type="primary"):
        try:
            frame = read_csv(content)
            with st.spinner("Predicting student outcomes..."):
                result = predict_students(frame, pipeline, metadata)
            st.session_state["batch_result"] = {"frame": frame, "result": result}
        except (ValueError, UnicodeDecodeError, csv.Error) as error:
            st.session_state.pop("batch_result", None)
            st.error(str(error))
    stored = st.session_state.get("batch_result")
    if not stored:
        return
    frame, result = stored["frame"], stored["result"]
    st.success(f"Predictions ready for {len(result):,} students.")
    shown = result.copy()
    for name in metadata["classes"]:
        shown[f"P({name})"] *= 100
    if "student_id" in frame:
        shown.insert(0, "Student ID", frame["student_id"].astype(str))
    st.dataframe(shown, hide_index=True, width="stretch",
                 column_config={f"P({name})": st.column_config.NumberColumn(format="%.1f%%")
                                for name in metadata["classes"]})
    inputs = frame.drop(columns=PREDICTION_COLUMNS, errors="ignore")
    download = pd.concat([inputs.reset_index(drop=True), result.reset_index(drop=True)], axis=1)
    st.download_button("Download predictions", download.to_csv(index=False).encode(),
                       file_name="student_predictions.csv", mime="text/csv", key="predictions_csv", on_click="ignore")
    position = st.selectbox("Student to explain", list(range(len(frame))),
                           format_func=lambda value: f"Row {value + 1}", key="batch_row")
    with st.spinner("Calculating the selected student's explanation..."):
        explanation = explain_student(frame.iloc[[position]], pipeline, metadata)
    waterfall(explanation)


def about_model():
    st.subheader("The model behind the predictions")
    st.write("This XGBoost model uses a first-semester profile to distinguish Dropout, Enrolled and Graduate. It was selected by training cross-validation and then evaluated on a separate test set.")
    scores = metadata["metrics"]
    cols = st.columns(3)
    cols[0].metric("CV Dropout AP", f"{scores['cv_dropout_ap_mean']:.4f}")
    cols[1].metric("Test Dropout AP", f"{scores['test_dropout_ap']:.4f}")
    cols[2].metric("Test accuracy", f"{scores['test_accuracy']:.1%}")
    st.write("The Enrolled class is harder to distinguish. These results describe one historical dataset and do not establish performance on future student cohorts. SHAP explains how inputs affect this model, rather than why a student withdrew.")
    st.write("Source: 4,424 students in the UCI Predict Students' Dropout and Academic Success dataset. The training/test split is 80/20, stratified, with seed 42.")
    st.markdown(f"[Project repository]({REPOSITORY}) · [UCI dataset](https://archive.ics.uci.edu/dataset/697) · [Dataset license: CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)")


st.set_page_config(page_title="Student outcome explorer", layout="wide")
st.markdown("""
<style>
.block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
h1 { letter-spacing: -0.035em; }
[data-testid="stCaptionContainer"] { font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)
st.title("Student outcome explorer")
st.write("Explore student outcomes from the first-semester learning profile.")
try:
    paths = sorted((APP_DIR / "artifacts").iterdir()) + [APP_DIR / "data/feature_dictionary.json"]
    revision = tuple((path.stat().st_mtime_ns, path.stat().st_size) for path in paths if path.is_file())
    pipeline, metadata, examples = resources(revision)
    if st.session_state.get("model_revision") != revision:
        st.session_state["model_revision"] = revision
        st.session_state.pop("single_result", None)
        st.session_state.pop("batch_result", None)
except Exception:
    logging.exception("Could not load the prediction model")
    st.error("The prediction model could not be loaded. Please try again later.")
    st.stop()
assert {name for group in GROUPS.values() for name in group} == set(metadata["form_columns"])
mode = st.radio("View", ["Single student", "Batch CSV", "About the model"],
                horizontal=True, label_visibility="collapsed", key="view")
st.divider()
if mode == "Single student":
    single_student()
elif mode == "Batch CSV":
    batch_students()
else:
    about_model()
