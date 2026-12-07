import ast
import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/team19-week4-matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.utils import estimator_html_repr
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
APP = HERE.parent / "Alibek"
sys.path.insert(0, str(APP))

from modeling import NUMERIC, RANDOM_STATE, RAW_PREDICTORS, RATIO_FEATURES, make_pipeline
from prediction import explain_student, load_artifacts, readable_feature_name

CLASSES = ["Dropout", "Enrolled", "Graduate"]
COLORS = ["#a74048", "#c99839", "#356b8c"]


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(str(type(value)))


def metrics(estimator, X, y):
    probabilities = estimator.predict_proba(X)
    predicted = estimator.predict(X)
    result = {
        "dropout_ap": average_precision_score(np.asarray(y) == 0, probabilities[:, 0]),
        "macro_ap": average_precision_score(label_binarize(y, classes=[0, 1, 2]), probabilities, average="macro"),
        "roc_auc_ovr": roc_auc_score(y, probabilities, multi_class="ovr", average="macro"),
        "accuracy": accuracy_score(y, predicted),
        "precision_macro": precision_score(y, predicted, average="macro", zero_division=0),
        "recall_macro": recall_score(y, predicted, average="macro", zero_division=0),
        "f1_macro": f1_score(y, predicted, average="macro"),
        "mcc": matthews_corrcoef(y, predicted),
    }
    for code, name in enumerate(CLASSES):
        lower = name.lower()
        result.update({
            "precision_" + lower: precision_score(y, predicted, labels=[code], average="macro", zero_division=0),
            "recall_" + lower: recall_score(y, predicted, labels=[code], average="macro", zero_division=0),
            "f1_" + lower: f1_score(y, predicted, labels=[code], average="macro"),
            "roc_auc_" + lower: roc_auc_score(np.asarray(y) == code, probabilities[:, code]),
            "ap_" + lower: average_precision_score(np.asarray(y) == code, probabilities[:, code]),
        })
    return result


def historical_tuning():
    notebook = json.loads((REPOSITORY / "Week3/Team19_Week3_Modelling.ipynb").read_text())
    records = []
    for name, needle in [("Random Forest", "rf_search = tune("), ("Gradient Boosting", "gb_search = tune("), ("XGBoost", "xgb_search = tune(")]:
        cell_index, cell = next((i, cell) for i, cell in enumerate(notebook["cells"]) if needle in "".join(cell["source"]))
        output = "\n".join("".join(item.get("text", [])) for item in cell.get("outputs", []))
        parameters = ast.literal_eval(re.search(r"Best parameters: (\{[^\n]+\})", output).group(1))
        pre = re.search(r"Pre-tuning CV Dropout AP: ([\d.]+) ± ([\d.]+)", output)
        post = re.search(r"Post-tuning CV Dropout AP: ([\d.]+) ± ([\d.]+)", output)
        elapsed = re.search(r"tuning time: ([\d.]+) s", output)
        source = "".join(cell["source"])
        prefix = {"Random Forest": "rf_params", "Gradient Boosting": "gb_params", "XGBoost": "xgb_params"}[name]
        assignment = next(node for node in ast.parse(source).body if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == prefix for t in node.targets))
        search_source = ast.get_source_segment(source, assignment.value)
        records.append({"model": name, "best_params": {key.removeprefix("model__"): value for key, value in parameters.items()},
                        "pre_cv_mean": float(pre.group(1)), "pre_cv_sd": float(pre.group(2)),
                        "post_cv_mean": float(post.group(1)), "post_cv_sd": float(post.group(2)),
                        "tuning_seconds": float(elapsed.group(1)), "candidates": 50,
                        "cv_fits": 250, "source_cell_index": cell_index,
                        "source_execution_count": cell["execution_count"], "search_space_source": search_source})
    return records


def data_split():
    data = pd.read_csv(REPOSITORY / "data.csv", sep=";", encoding="utf-8-sig")
    data.columns = data.columns.str.strip()
    X_train, X_test, raw_train, raw_test = train_test_split(data[RAW_PREDICTORS], data["Target"], test_size=0.2, stratify=data["Target"], random_state=RANDOM_STATE)
    encoder = LabelEncoder().fit(raw_train)
    y_train = pd.Series(encoder.transform(raw_train), index=raw_train.index)
    y_test = pd.Series(encoder.transform(raw_test), index=raw_test.index)
    return data, X_train, X_test, y_train, y_test


def evaluate(name, pipeline, X_train, X_test, y_train, y_test):
    started = time.perf_counter()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=metrics, n_jobs=1, error_score="raise")
    fitted = clone(pipeline).fit(X_train, y_train)
    test = metrics(fitted, X_test, y_test)
    result = {"model": name, "metrics": {key: {"cv_mean": float(scores["test_" + key].mean()), "cv_sd": float(scores["test_" + key].std(ddof=1)), "test": float(value), "folds": scores["test_" + key].tolist()} for key, value in test.items()},
              "selected_features": int(fitted[:-1].transform(X_train.iloc[:1]).shape[1]), "evaluation_seconds": time.perf_counter() - started}
    print(name, "CV AP", result["metrics"]["dropout_ap"]["cv_mean"], "test AP", test["dropout_ap"], "MCC", test["mcc"], flush=True)
    return result, fitted


def bootstrap(y, raw, ratios):
    generator = np.random.default_rng(RANDOM_STATE)
    target = np.asarray(y) == 0
    changes = []
    for _ in range(1000):
        positions = generator.integers(0, len(target), len(target))
        changes.append(average_precision_score(target[positions], ratios[positions]) - average_precision_score(target[positions], raw[positions]))
    return {"resamples": 1000, "seed": RANDOM_STATE, "method": "paired student-level percentile bootstrap on the held-out test set", "delta_ap": float(average_precision_score(target, ratios) - average_precision_score(target, raw)), "ci_lower": float(np.quantile(changes, 0.025)), "ci_upper": float(np.quantile(changes, 0.975)), "bootstrap_mean": float(np.mean(changes))}


def no_academic_pipeline(model):
    pipeline = make_pipeline(model, ratios=False)
    pipeline.set_params(features="passthrough")
    transformer = pipeline.named_steps["preprocess"]
    transformer.transformers = [(name, step, [column for column in columns if not column.startswith("Curricular units 1st sem") and column != "zero_enrolled_1st"]) for name, step, columns in transformer.transformers]
    return pipeline


def save_figure(name):
    plt.gcf().savefig(HERE / "figures" / (name + ".png"), dpi=220, bbox_inches="tight", facecolor="white")
    plt.gcf().savefig(HERE / "figures" / (name + ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close()


def build():
    HERE.mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    data, X_train, X_test, y_train, y_test = data_split()
    tuning = historical_tuning()
    params = {row["model"]: row["best_params"] for row in tuning}
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(**params["Random Forest"], random_state=RANDOM_STATE, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(**params["Gradient Boosting"], random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(**params["XGBoost"], random_state=RANDOM_STATE, n_jobs=1, early_stopping_rounds=None),
    }
    table, fitted = {}, {}
    for name, model in models.items():
        table[name], fitted[name] = evaluate(name, make_pipeline(model), X_train, X_test, y_train, y_test)
    exported, metadata, examples = load_artifacts()
    parity = float(np.max(np.abs(exported.predict_proba(X_test) - fitted["XGBoost"].predict_proba(X_test))))
    assert parity == 0
    assert np.isclose(table["XGBoost"]["metrics"]["dropout_ap"]["cv_mean"], 0.8339312934311198, atol=1e-12)
    ablations = {"Full pipeline": table["XGBoost"]}
    raw_models, ratio_comparisons = {}, {}
    for name in ["Logistic Regression", "XGBoost"]:
        result, raw_model = evaluate(name + " without ratios", make_pipeline(clone(models[name]), ratios=False), X_train, X_test, y_train, y_test)
        raw_models[name] = raw_model
        if name == "XGBoost":
            ablations["Without engineered ratios"] = result
        delta = np.asarray(table[name]["metrics"]["dropout_ap"]["folds"]) - np.asarray(result["metrics"]["dropout_ap"]["folds"])
        ratio_comparisons[name] = {"raw": result, "ratios": table[name], "cv_paired_delta_mean": float(delta.mean()), "cv_paired_delta_sd": float(delta.std(ddof=1)), "cv_paired_delta_folds": delta.tolist(), "cv_positive_folds": int((delta > 0).sum()), "test_bootstrap": bootstrap(y_test, raw_model.predict_proba(X_test)[:, 0], fitted[name].predict_proba(X_test)[:, 0])}
    without_selection = make_pipeline(clone(models["XGBoost"]))
    without_selection.set_params(select="passthrough")
    ablations["Without feature selection"], _ = evaluate("XGBoost without selection", without_selection, X_train, X_test, y_train, y_test)
    ablations["Without first-semester academics"], _ = evaluate("XGBoost without first-semester academics", no_academic_pipeline(clone(models["XGBoost"])), X_train, X_test, y_train, y_test)
    default_xgb = XGBClassifier(random_state=RANDOM_STATE, n_jobs=1, early_stopping_rounds=None)
    ablations["Default XGBoost hyperparameters"], _ = evaluate("Default XGBoost", make_pipeline(default_xgb), X_train, X_test, y_train, y_test)
    full_cv = table["XGBoost"]["metrics"]["dropout_ap"]["cv_mean"]
    for row in ablations.values():
        row["delta_cv_ap_vs_full"] = row["metrics"]["dropout_ap"]["cv_mean"] - full_cv
    best = fitted["XGBoost"]
    predicted, probabilities = best.predict(X_test), best.predict_proba(X_test)
    transformed = best[:-1].transform(X_test)
    all_explanations = shap.TreeExplainer(best.named_steps["model"])(transformed)
    dropout = all_explanations[:, :, 0]
    mean_absolute = np.abs(dropout.values).mean(axis=0)
    order = np.argsort(mean_absolute)[::-1]
    global_shap = [{"feature": str(transformed.columns[i]), "label": readable_feature_name(str(transformed.columns[i]), metadata), "mean_abs_shap": float(mean_absolute[i]), "value_shap_spearman": float(pd.Series(transformed.iloc[:, i].to_numpy()).corr(pd.Series(dropout.values[:, i]), method="spearman"))} for i in order]
    local = []
    for row_id in [2253, 2117]:
        position = X_test.index.get_loc(row_id)
        explanation = explain_student(X_test.loc[[row_id]], best, metadata)
        ranked = np.argsort(np.abs(explanation.values))[::-1][:10]
        local.append({"row_id": row_id, "true_class": CLASSES[int(y_test.loc[row_id])], "prediction": CLASSES[int(predicted[position])], "probabilities": {name: float(probabilities[position, i]) for i, name in enumerate(CLASSES)}, "values": X_test.loc[row_id].to_dict(), "base_value": float(explanation.base_values), "dropout_margin": float(explanation.base_values + explanation.values.sum()), "top_effects": [{"feature": explanation.feature_names[i], "value": float(explanation.data[i]), "shap": float(explanation.values[i])} for i in ranked]})
    errors = pd.DataFrame({"course": X_test["Course"], "true": np.asarray(y_test), "predicted": predicted, "incorrect": predicted != np.asarray(y_test), "zero_enrolled": X_test["Curricular units 1st sem (enrolled)"].eq(0)})
    courses = errors.groupby("course").agg(n=("incorrect", "size"), errors=("incorrect", "sum"), error_rate=("incorrect", "mean"), zero_enrolled=("zero_enrolled", "sum")).sort_values(["error_rate", "n"], ascending=[False, False])
    courses = courses.reset_index().to_dict(orient="records")
    group_results = []
    for label, mask in [("Zero first-semester enrolments", X_test["Curricular units 1st sem (enrolled)"].eq(0)), ("Positive first-semester enrolments", X_test["Curricular units 1st sem (enrolled)"].gt(0)), ("Course 171, zero enrolments", X_test["Course"].eq(171) & X_test["Curricular units 1st sem (enrolled)"].eq(0)), ("Age under 25", X_test["Age at enrollment"].lt(25)), ("Age 25 or older", X_test["Age at enrollment"].ge(25)), ("Gender code 0", X_test["Gender"].eq(0)), ("Gender code 1", X_test["Gender"].eq(1))]:
        group_results.append({"group": label, "n": int(mask.sum()), "errors": int((predicted[mask] != np.asarray(y_test)[mask]).sum()), "accuracy": float(accuracy_score(np.asarray(y_test)[mask], predicted[mask]))})
    results = {
        "project": "Team 19 — Student Dropout and the First-Semester Learning Profile",
        "data": {"rows": len(data), "original_predictors": 36, "excluded_for_timing": 8, "raw_predictors_before_cleaning": 28, "used_raw_predictors": 24, "encoded_features": 96, "selected_features": 43, "missing_cells": int(data.isna().sum().sum()), "duplicate_rows": int(data.duplicated().sum()), "class_counts": data["Target"].value_counts().to_dict(), "train_rows": len(X_train), "test_rows": len(X_test), "train_counts": {name: int((y_train == i).sum()) for i, name in enumerate(CLASSES)}, "test_counts": {name: int((y_test == i).sum()) for i, name in enumerate(CLASSES)}, "zero_enrolled_total": int(data["Curricular units 1st sem (enrolled)"].eq(0).sum()), "share_train_enrolled_5_to_7": float(X_train["Curricular units 1st sem (enrolled)"].between(5, 7).mean())},
        "models": table, "tuning": tuning, "ratio_comparisons": ratio_comparisons, "ablations": ablations,
        "shap": {"scale": "Dropout raw margin, not probability points", "background": "TreeExplainer tree-path-dependent default", "global": global_shap, "local": local},
        "errors": {"confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1, 2]).tolist(), "courses": courses, "groups": group_results},
        "provenance": {"random_state": 42, "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)", "selection": "highest training-CV Dropout AP; all configurations frozen from Week 3", "test_use": "held-out descriptive evaluation and paired bootstrap; not model selection", "pipeline_parity_max_error": parity, "dataset_sha256": hashlib.sha256((REPOSITORY / "data.csv").read_bytes()).hexdigest(), "week3_sha256": hashlib.sha256((REPOSITORY / "Week3/Team19_Week3_Modelling.ipynb").read_bytes()).hexdigest(), "artifact_sha256": hashlib.sha256((APP / "artifacts/pipeline.joblib").read_bytes()).hexdigest(), "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "shap": shap.__version__, "numpy": np.__version__, "pandas": pd.__version__}},
        "evidence_cells": {"setup_and_reproduction": 1, "dataset": 2, "pipeline": 3, "engineering": 4, "model_comparison": 5, "per_class_metrics": 6, "tuning": 7, "paired_bootstrap": 8, "ablation": 9, "global_shap": 10, "local_correct": 11, "local_error": 12, "confusion": 13, "error_patterns": 14, "provenance": 15},
    }
    (HERE / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=json_default) + "\n")
    print("RESULTS_JSON_READY", flush=True)
    html = "<html><head><meta charset='utf-8'><style>body{font-family:Arial;padding:24px}h2{font-size:18px}pre{background:#f5f7fa;padding:12px;font-size:13px;line-height:1.5}</style></head><body><h2>Team19_Week4_Evidence.ipynb · In [3]</h2><pre>parameters = next(row['best_params'] for row in results['tuning'] if row['model'] == 'XGBoost')\npipeline = make_pipeline(XGBClassifier(**parameters, random_state=42, n_jobs=1))\npipeline.fit(X_train, y_train)\ndisplay(pipeline)</pre>" + estimator_html_repr(best) + "</body></html>"
    (HERE / "pipeline_output.html").write_text(html)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for code, name in enumerate(CLASSES):
        mask = np.asarray(y_train) == code
        axes[0].hist(X_train.loc[mask, "Curricular units 1st sem (approved)"], bins=np.arange(0, 28, 1), alpha=0.55, density=True, label=name, color=COLORS[code])
        ratio = X_train.loc[mask, "Curricular units 1st sem (approved)"] / X_train.loc[mask, "Curricular units 1st sem (enrolled)"].clip(lower=1)
        axes[1].hist(ratio, bins=np.linspace(0, 1, 21), alpha=0.55, density=True, label=name, color=COLORS[code])
    axes[0].set(xlabel="Approved first-semester units", ylabel="Density", title="Raw count")
    axes[1].set(xlabel="Approved / max(enrolled, 1)", ylabel="Density", title="Ratio relative to study load")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    save_figure("engineering_before_after")
    cm = np.asarray(results["errors"]["confusion_matrix"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
    for ax, values, title in [(axes[0], cm, "Held-out counts"), (axes[1], cm / cm.sum(axis=1, keepdims=True), "Within each true class")]:
        ax.imshow(values, cmap="Blues", aspect="auto")
        for row in range(3):
            for column in range(3):
                value = values[row, column]
                label = str(value) if title == "Held-out counts" else f"{value:.1%}"
                ax.text(column, row, label, ha="center", va="center", color="white" if value > values.max() * 0.55 else "#172735", fontsize=12)
        ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES, xlabel="Predicted outcome", ylabel="Recorded outcome", title=title)
    fig.tight_layout()
    save_figure("confusion_matrix")
    display_names = [readable_feature_name(str(name), metadata) for name in transformed.columns]
    pretty = shap.Explanation(values=dropout.values, base_values=dropout.base_values, data=transformed.to_numpy(), feature_names=display_names)
    shap.plots.beeswarm(pretty, max_display=12, show=False, plot_size=(10, 6))
    plt.title("Dropout contributions across the held-out students", fontsize=12)
    plt.tight_layout()
    save_figure("shap_global")
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    top = global_shap[:12][::-1]
    ax.barh([row["label"] for row in top], [row["mean_abs_shap"] for row in top], color="#356b8c")
    ax.set(xlabel="Mean absolute SHAP value (Dropout raw score)", title="Approval ratio is the strongest model signal")
    fig.tight_layout()
    save_figure("shap_importance")
    for row_id, name in [(2253, "shap_local_correct"), (2117, "shap_local_error")]:
        explanation = explain_student(X_test.loc[[row_id]], best, metadata)
        shap.plots.waterfall(explanation, max_display=10, show=False)
        save_figure(name)
    selected = courses[:]
    selected = [row for row in selected if row["n"] >= 20]
    fig, ax = plt.subplots(figsize=(9.2, 4))
    ax.bar([str(row["course"]) for row in selected], [100 * row["error_rate"] for row in selected], color="#356b8c")
    ax.set(xlabel="Course code (at least 20 held-out students)", ylabel="Misclassified students (%)", title="Error rates vary across programmes")
    for i, row in enumerate(selected):
        ax.text(i, 100 * row["error_rate"] + 0.7, f"n={row['n']}", ha="center", fontsize=8)
    fig.tight_layout()
    save_figure("errors_by_course")
    rows = list(ablations)
    values = [ablations[name]["metrics"]["dropout_ap"]["cv_mean"] for name in rows]
    errors_sd = [ablations[name]["metrics"]["dropout_ap"]["cv_sd"] for name in rows]
    fig, ax = plt.subplots(figsize=(9.2, 4))
    ax.barh(rows[::-1], values[::-1], xerr=errors_sd[::-1], color=["#356b8c"] * 4 + ["#a74048"], capsize=3)
    ax.set(xlabel="Training-CV Dropout AP (mean ± fold SD)", xlim=(0.55, 0.89), title="Removing first-semester evidence has the largest effect")
    fig.tight_layout()
    save_figure("ablation_comparison")
    predictions = X_test.copy()
    predictions.insert(0, "record_id", X_test.index)
    predictions["true_class"] = [CLASSES[int(code)] for code in y_test]
    predictions["prediction"] = [CLASSES[int(code)] for code in predicted]
    for code, name in enumerate(CLASSES):
        predictions["P(" + name + ")"] = probabilities[:, code]
    predictions.to_csv(HERE / "heldout_predictions.csv", index=False)
    return results


if __name__ == "__main__":
    build()
