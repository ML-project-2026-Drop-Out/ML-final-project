import base64
import io
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "team19-backup-matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from prediction import explain_student, load_artifacts, predict_students


APP_DIR = Path(__file__).resolve().parent
FIELDS = [
    ("Enrolled first-semester units", "Curricular units 1st sem (enrolled)"),
    ("Passed first-semester units", "Curricular units 1st sem (approved)"),
    ("First-semester grade", "Curricular units 1st sem (grade)"),
    ("Credited first-semester units", "Curricular units 1st sem (credited)"),
    ("First-semester evaluations", "Curricular units 1st sem (evaluations)"),
    ("Units without evaluation", "Curricular units 1st sem (without evaluations)"),
    ("Age at enrolment", "Age at enrollment"),
    ("Course code", "Course"),
]


def main():
    pipeline, metadata, examples = load_artifacts()
    profiles = []
    for example in examples:
        frame = pd.DataFrame([example["values"]])
        result = predict_students(frame, pipeline, metadata).iloc[0]
        probabilities = {name: float(result[f"P({name})"]) for name in metadata["classes"]}
        assert np.array_equal(list(probabilities.values()), list(example["probabilities"].values()))
        explanation = explain_student(frame, pipeline, metadata)
        shap.plots.waterfall(explanation, max_display=10, show=False)
        figure = plt.gcf()
        figure.set_size_inches(10, 6)
        figure.tight_layout()
        image = io.BytesIO()
        figure.savefig(image, format="png", dpi=140, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        profiles.append({
            "id": example["id"],
            "label": example["label"],
            "prediction": result["Prediction"],
            "true_class": example["true_class"],
            "probabilities": probabilities,
            "facts": [{"label": label, "value": example["values"][column]} for label, column in FIELDS],
            "shap_image": "data:image/png;base64," + base64.b64encode(image.getvalue()).decode(),
        })
    payload = json.dumps(profiles, ensure_ascii=False).replace("<", "\\u003c")
    html = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student outcome explorer — Offline demo</title>
<style>
:root { color-scheme: light; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #17212f; background: #fff; }
* { box-sizing: border-box; }
body { margin: 0; font-size: 16px; line-height: 1.55; }
main { max-width: 960px; padding: 48px 28px; margin: auto; }
h1 { font-size: clamp(1.9rem, 5vw, 2.7rem); line-height: 1.15; margin: 0 0 12px; letter-spacing: -0.035em; }
h2 { font-size: 1.35rem; line-height: 1.3; margin: 0 0 16px; }
p { margin: 0 0 14px; }
.muted { color: #526071; }
.notice { padding: 16px 18px; border-left: 4px solid #2563eb; background: #f1f6ff; margin: 24px 0 28px; }
label { display: block; font-weight: 650; margin-bottom: 8px; }
select { width: 100%; padding: 12px; border: 1px solid #a9b4c2; border-radius: 6px; background: #fff; color: inherit; font: inherit; }
select:focus-visible { outline: 3px solid #b8d2ff; outline-offset: 2px; }
section { padding: 30px 0; border-bottom: 1px solid #e3e8ee; }
.outcome { display: flex; gap: 24px 48px; flex-wrap: wrap; margin-bottom: 24px; }
.outcome span { display: block; color: #526071; }
.outcome strong { font-size: 1.5rem; font-weight: 650; }
.probability { margin: 16px 0; }
.probability-label { display: flex; justify-content: space-between; gap: 16px; margin-bottom: 7px; }
.track { height: 9px; background: #e9eef5; border-radius: 5px; overflow: hidden; }
.bar { height: 100%; width: 0; background: #2563eb; }
table { border-collapse: collapse; width: 100%; }
th, td { padding: 11px 0; border-bottom: 1px solid #edf0f4; vertical-align: top; }
th { text-align: left; font-weight: 500; padding-right: 18px; }
td { text-align: right; font-variant-numeric: tabular-nums; }
img { display: block; width: 100%; height: auto; margin-top: 18px; }
footer { padding-top: 24px; color: #526071; }
@media (max-width: 560px) { main { padding: 28px 18px; } section { padding: 24px 0; } .outcome { gap: 18px 28px; } }
</style>
</head>
<body>
<main>
<h1>Student outcome explorer</h1>
<p class="muted">First-semester learning profile · Project 19</p>
<div class="notice"><strong>Offline demo — fixed examples only.</strong><br>This backup shows four saved model outputs and explanations. New predictions are not calculated.</div>
<label for="profile">Recorded profile</label>
<select id="profile" aria-describedby="record-id"></select>
<p id="record-id" class="muted" style="margin-top:10px"></p>
<section aria-labelledby="outcome-title">
<h2 id="outcome-title">Prediction and recorded outcome</h2>
<div class="outcome"><div><span>Model prediction</span><strong id="prediction"></strong></div><div><span>Recorded outcome</span><strong id="recorded"></strong></div></div>
<div id="probabilities"></div>
</section>
<section aria-labelledby="inputs-title">
<h2 id="inputs-title">Selected student inputs</h2>
<table><tbody id="facts"></tbody></table>
</section>
<section aria-labelledby="shap-title">
<h2 id="shap-title">Why this Dropout score?</h2>
<p class="muted">Red effects raise the Dropout score; blue effects lower it. Effects use the model's raw score scale, not percentage points. Numeric feature values are shown in their original units.</p>
<img id="shap" alt="Saved SHAP waterfall for the selected student" width="1400" height="840">
</section>
<footer>These are real held-out UCI dataset records evaluated with the exported XGBoost Pipeline. They demonstrate model behaviour and include an incorrect prediction. Use the live application for new inputs.</footer>
</main>
<script id="demo-data" type="application/json">__PROFILES__</script>
<script>
const profiles = JSON.parse(document.getElementById("demo-data").textContent);
const selector = document.getElementById("profile");
const percent = new Intl.NumberFormat("en", {style: "percent", maximumFractionDigits: 2});
const number = new Intl.NumberFormat("en", {maximumFractionDigits: 2});
for (const profile of profiles) {
    const option = document.createElement("option");
    option.value = profile.id;
    option.textContent = profile.label;
    selector.append(option);
}
function renderProfile() {
    const profile = profiles.find(item => item.id === selector.value);
    document.getElementById("record-id").textContent = "Dataset record " + profile.id;
    document.getElementById("prediction").textContent = profile.prediction;
    document.getElementById("recorded").textContent = profile.true_class;
    const probabilities = document.getElementById("probabilities");
    probabilities.replaceChildren();
    for (const [name, value] of Object.entries(profile.probabilities)) {
        const row = document.createElement("div");
        row.className = "probability";
        const label = document.createElement("div");
        label.className = "probability-label";
        const title = document.createElement("span");
        title.textContent = name;
        const score = document.createElement("strong");
        score.textContent = percent.format(value);
        score.dataset.probability = String(value);
        label.append(title, score);
        const track = document.createElement("div");
        track.className = "track";
        const bar = document.createElement("div");
        bar.className = "bar";
        bar.style.width = (100 * value) + "%";
        bar.setAttribute("role", "progressbar");
        bar.setAttribute("aria-label", name);
        bar.setAttribute("aria-valuenow", String(100 * value));
        bar.setAttribute("aria-valuemin", "0");
        bar.setAttribute("aria-valuemax", "100");
        track.append(bar);
        row.append(label, track);
        probabilities.append(row);
    }
    const facts = document.getElementById("facts");
    facts.replaceChildren();
    for (const fact of profile.facts) {
        const row = document.createElement("tr");
        const label = document.createElement("th");
        label.scope = "row";
        label.textContent = fact.label;
        const value = document.createElement("td");
        value.textContent = number.format(fact.value);
        row.append(label, value);
        facts.append(row);
    }
    const plot = document.getElementById("shap");
    plot.src = profile.shap_image;
    plot.alt = "Saved Dropout SHAP waterfall for dataset record " + profile.id;
}
selector.addEventListener("change", renderProfile);
renderProfile();
</script>
</body>
</html>
'''.replace("__PROFILES__", payload)
    output = APP_DIR / "demo_backup.html"
    output.write_text(html)
    print(f"Saved {output} ({output.stat().st_size:,} bytes)")
    print("Four fixed examples; exact stored probabilities and generated SHAP waterfalls")


if __name__ == "__main__":
    main()
