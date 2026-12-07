import argparse
import json
import re
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


HERE = Path(__file__).resolve().parent
WEEK4 = HERE.parent
ROOT = WEEK4.parent
ANALYSIS = WEEK4 / "analysis"
TEMPLATE = WEEK4 / "TeamNumber_Week4_Slides_TEMPLATE.pptx"
OUTPUT = WEEK4 / "Team19_Week4_Slides.pptx"
REPO = "https://github.com/ML-project-2026-Drop-Out/ML-final-project"
EVIDENCE = "Team19_Week4_Evidence.ipynb"
W2 = "Team19_Week2_FeatureEngineering.ipynb"
W3 = "Team19_Week3_Modelling.ipynb"


def write_frame(frame, value, size, heading=False, centered=False):
    first = next((r for p in frame.paragraphs for r in p.runs), None)
    style = deepcopy(first._r.rPr) if first is not None and first._r.rPr is not None else None
    frame.clear()
    frame.word_wrap = True
    for i, line in enumerate(str(value).split("\n")):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.space_before = Pt(0)
        paragraph.space_after = Pt(3 if heading else 1)
        paragraph.line_spacing = 1.02
        if centered:
            paragraph.alignment = PP_ALIGN.CENTER
        run = paragraph.add_run()
        if style is not None:
            run._r.insert(0, deepcopy(style))
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bool(heading and i == 0)


def box(presentation, slide, shape, value, size=14, heading=False):
    target = presentation.slides[slide - 1].shapes[shape]
    write_frame(target.text_frame, value, size, heading)
    return target


def table(presentation, slide, shape, rows, size=11, heights=None):
    target = presentation.slides[slide - 1].shapes[shape]
    result = target.table
    assert len(rows) == len(result.rows)
    assert all(len(row) == len(result.columns) for row in rows)
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            cell = result.cell(row_index, column_index)
            write_frame(cell.text_frame, value, size, row_index == 0)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.045)
            cell.margin_right = Inches(0.045)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
        if heights:
            result.rows[row_index].height = Inches(heights[row_index])
    return result


def image(presentation, slide, shape, path):
    target = presentation.slides[slide - 1].shapes[shape]
    target.text_frame.clear()
    with Image.open(path) as picture:
        ratio = picture.width / picture.height
    width = min(target.width, target.height * ratio)
    height = width / ratio
    presentation.slides[slide - 1].shapes.add_picture(
        str(path), int(target.left + (target.width - width) / 2),
        int(target.top + (target.height - height) / 2), int(width), int(height),
    )


def notes(presentation, slide, value):
    presentation.slides[slide - 1].notes_slide.notes_text_frame.text = value


def rounded(number):
    return f"{number:.4f}"


def source(presentation, slide, shape, value, size=9.5):
    target = box(presentation, slide, shape, "Source: " + value, size)
    target.height = Inches(0.65)


def confusion_figure(results):
    counts = np.asarray(results["errors"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.2, 3.7))
    ax.imshow(counts, cmap="Blues", vmin=0, vmax=counts.max())
    ax.set_xticks([0, 1, 2], ["Dropout", "Enrolled", "Graduate"], fontsize=11)
    ax.set_yticks([0, 1, 2], ["Dropout", "Enrolled", "Graduate"], fontsize=11)
    ax.set_xlabel("Predicted outcome", fontsize=11)
    ax.set_ylabel("Recorded outcome", fontsize=11)
    ax.set_title("885 held-out records", fontsize=12)
    for row in range(3):
        for column in range(3):
            ax.text(column, row, str(counts[row, column]), ha="center", va="center", fontsize=15, color="white" if counts[row, column] > counts.max() / 2 else "#153c4b")
    fig.tight_layout()
    fig.savefig(HERE / "confusion_counts.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build():
    results = json.loads((ANALYSIS / "results.json").read_text())
    deployment = json.loads((WEEK4 / "deployment.json").read_text())
    references = json.loads((WEEK4 / "references.json").read_text())
    public_url = deployment.get("public_url") or "Public URL pending deployment"
    p = Presentation(TEMPLATE)
    models = results["models"]
    lr = results["ratio_comparisons"]["Logistic Regression"]
    bootstrap = lr["test_bootstrap"]
    ablations = results["ablations"]
    confusion_figure(results)
    box(p, 1, 0, "Student dropout and the\nfirst-semester learning profile", 31, True)
    box(p, 1, 1, "Team 19  ·  MSc Machine Learning Group Project  ·  7 December 2026", 15)
    box(p, 1, 3, "Kim Yuriy, 26MD0634: Feature Engineer\nBaisholanov Alibek, 26MD0632: Modelling & Deployment Lead\nSeidazym Aknur, 26MD0372: Report Lead & Evaluation", 12)
    box(p, 1, 5, "UCI: Predict Students' Dropout and Academic Success [1]", 12)
    box(p, 1, 7, public_url, 12)
    box(p, 1, 9, REPO, 10.5)
    table(p, 2, 1, [
        ["Part of the talk", "Slides", "Time", "Speaker"],
        ["1. Research question and why it matters", "3", "1 min", "Yuriy"],
        ["2. Data and one feature engineering insight", "4–5", "1.5 min", "Yuriy"],
        ["3. Model comparison, ablation and SHAP", "6–8", "2 min", "Aknur"],
        ["4. Live demo of our app", "9", "2 min", "Alibek"],
        ["5. Errors, limitations and our answer", "10–11", "1 min", "Aknur / Alibek"],
        ["Questions and answers: any member, any topic", "11", "5 min", "Everyone"],
    ], 11)
    box(p, 3, 2, "Main question: Does adding first-semester passed/enrolled and without-evaluations/enrolled ratios improve held-out Dropout AP for a fixed Logistic Regression pipeline?", 15)
    box(p, 3, 4, "Why it matters\nFour passed units out of four and four out of eight imply different progress. We test whether normalising study load adds predictive value.", 13, True)
    box(p, 3, 6, "Sub-questions\nDoes the effect persist for XGBoost?\nHow much signal is lost without first-semester academic fields?", 13, True)
    box(p, 3, 8, "Changed since proposal?\nNo. The main question, split and primary metric are unchanged. Week 4 adds the proposed bootstrap and component ablations.", 13, True)
    box(p, 4, 2, "4,424", 30)
    box(p, 4, 5, "36", 30)
    box(p, 4, 8, "32 / 18 / 50%", 21)
    box(p, 4, 9, "Dropout / Enrolled / Graduate", 10.5)
    box(p, 4, 11, "0%", 30)
    box(p, 4, 13, "Target: Dropout, Enrolled or Graduate — three-class classification\nSplit: 3,539 train / 885 test (80 / 20%), stratified, random_state = 42\nChallenge: overlapping outcomes, nominal codes and uncertain observation times. Exclude six semester-2 fields, Debtor and Tuition fees up to date.", 14)
    source(p, 4, 14, f"{EVIDENCE}, In[2]; {W2}, In[2–4].")
    image(p, 5, 2, ANALYSIS / "figures/engineering_before_after.png")
    box(p, 5, 4, "What we did\nConstruct passed/max(enrolled, 1) and without-evaluations/max(enrolled, 1).", 12.5, True)
    box(p, 5, 6, "Why we did it\nSeparate academic progress from study load. Keep a zero-enrolment flag in both comparison arms.", 12.5, True)
    box(p, 5, 8, "Effect on baseline CV AP\nCleaned raw: 0.8254 → both ratios: 0.8244. The expected gain did not appear.", 12.5, True)
    source(p, 5, 9, f"{EVIDENCE}, In[4]; {W2}, In[15, 17–20]. Training data only in plots.")
    comparison = [["Model", "Tuned with", "CV AP\nmean ± SD", "Test F1\nmacro", "ROC-AUC\nOvR macro", "Test AP\nDropout", "Test MCC"]]
    for name, row in models.items():
        metrics = row["metrics"]
        display_name = {"Logistic Regression": "Logistic Regression\n(baseline)", "Gradient Boosting": "Gradient Boosting", "XGBoost": "XGBoost\n(selected by CV)"}.get(name, name)
        comparison.append([display_name, "None" if name == "Logistic Regression" else "Random\n50 × 5 folds", f"{metrics['dropout_ap']['cv_mean']:.4f}\n± {metrics['dropout_ap']['cv_sd']:.4f}", rounded(metrics["f1_macro"]["test"]), rounded(metrics["roc_auc_ovr"]["test"]), rounded(metrics["dropout_ap"]["test"]), rounded(metrics["mcc"]["test"])])
    table(p, 6, 1, comparison, 10.5, [0.43, 0.45, 0.45, 0.45, 0.45])
    p.slides[5].shapes[2].top = Inches(3.48)
    p.slides[5].shapes[2].height = Inches(0.72)
    box(p, 6, 2, "Among the four Week 3 configurations, XGBoost has the highest CV Dropout AP: 0.8339 versus 0.8224 for LR. LR scores higher on this test split (0.8325 versus 0.8282); the test set did not choose the deployed model.", 13)
    p.slides[5].shapes[3].top = Inches(4.36)
    source(p, 6, 3, f"{EVIDENCE}, In[5–6]; {W3}, In[17]. AP is average precision, not trapezoidal PR area.")
    experiment_names = ["Full pipeline", "Without feature selection", "Without engineered ratios", "Default XGBoost hyperparameters", "Without first-semester academics"]
    display_names = ["Full pipeline", "Without feature selection", "Without engineered ratios", "Default hyperparameters", "Without semester-1 academics"]
    rows = [["Experiment: one component removed", "CV Dropout AP", "Change vs full"]]
    for name, label in zip(experiment_names, display_names):
        item = ablations[name]
        rows.append([label, rounded(item["metrics"]["dropout_ap"]["cv_mean"]), "reference" if name == "Full pipeline" else f"{item['delta_cv_ap_vs_full']:+.4f}"])
    table(p, 7, 1, rows, 10.8, [0.42] + [0.43] * 5)
    box(p, 7, 3, "What we learned\nFirst-semester academic evidence matters most: removing it loses 0.2024 AP.\nTuning adds 0.0306 AP. Removing L1 selection improves CV by 0.0051.\nThe frozen selector was compact, but is not optimal for XGBoost.", 12.2, True)
    source(p, 7, 4, f"{EVIDENCE}, In[9]. Parameters fixed except the default-parameter arm; train-only refits.")
    image(p, 8, 2, ANALYSIS / "figures/shap_importance.png")
    box(p, 8, 3, "Top features in the Dropout score\nPassed/enrolled ratio: lower progress tends to raise the score.\nAge: older entrants tend to receive a higher score in this sample.\nPassed units: more passes tend to lower the score.\nLink to our question: a high SHAP rank does not prove that adding a redundant ratio improves AP.", 13, True)
    source(p, 8, 4, f"{EVIDENCE}, In[10]; {W3}, In[19]. Mean |SHAP| on 885 test rows; raw-margin scale [6].")
    box(p, 9, 2, "Open: " + public_url, 17)
    box(p, 9, 5, "Input we will enter\nProfile: Low first-semester progress, record 2253. Enrolled = 5, passed = 0, grade = 0, age = 49.", 13, True)
    box(p, 9, 8, "Prediction we expect\nDropout: 99.7%. The recorded outcome is Dropout. Show all three probabilities.", 13, True)
    box(p, 9, 11, "What the SHAP waterfall shows\nPassed/enrolled = 0: +1.076. Mother's qualification unknown: +0.625. Effects are raw-score units, not probability points.", 12.5, True)
    box(p, 9, 14, "Backup if the app fails\nOpen Week4/Alibek/demo_backup.html locally. Four saved profiles; tested offline. It does not predict new inputs.", 12.5, True)
    image(p, 10, 2, HERE / "confusion_counts.png")
    box(p, 10, 4, "Pattern in the errors\nOnly 36/159 Enrolled cases are correct; 53 become Dropout and 70 Graduate. Record 2117 passed 8/8 units but later dropped out; predicted Graduate (92.6%).", 12.5, True)
    box(p, 10, 6, "Specific limitation and next step\nNo cohort or withdrawal dates: we cannot prove that a warning preceded dropout. Next: collect time-stamped cohorts and evaluate on a later cohort, with course-level error audits.", 12.5, True)
    source(p, 10, 7, f"{EVIDENCE}, In[12–14]. Confusion counts on the fixed 885-row holdout.")
    box(p, 11, 2, f"Our question: Do the two workload ratios improve fixed-LR Dropout AP?\nOur answer: No clear evidence. Test ΔAP = {bootstrap['delta_ap']:+.4f}; 95% paired-bootstrap CI [{bootstrap['ci_lower']:+.4f}, {bootstrap['ci_upper']:+.4f}] includes zero. The gain is not consistent across CV folds.", 16)
    box(p, 11, 4, "Live app\n" + public_url, 14, True)
    box(p, 11, 6, "Code and notebooks\n" + REPO, 11.5, True)
    box(p, 12, 1, "E1–E9 document the Pipeline, engineering and selection decisions, tuning results, unsuccessful experiments, individual contributions, AI assistance, reproducible sources and references. These slides support the Q&A and are not part of the timed talk.", 17)
    box(p, 13, 5, "SimpleImputer\nmedian: numeric; mode: codes/flags", 10.8)
    box(p, 13, 8, "ColumnTransformer\none-hot rare-level pooling; StandardScaler", 10.8)
    box(p, 13, 11, "L1 SelectFromModel\nC = 0.1, saga; 43/96 retained", 10.8)
    box(p, 13, 14, "XGBoost\n504 trees, depth 2, learning rate 0.05", 10.8)
    p.slides[12].shapes[15].height = Inches(2.3)
    p.slides[12].shapes[16].height = Inches(2.3)
    image(p, 13, 16, HERE / "pipeline_evidence.png")
    p.slides[12].shapes[17].top = Inches(4.72)
    source(p, 13, 17, f"{EVIDENCE}, In[3]; {W2}, In[31]. 36 original → 28 eligible → 24 used → 96 encoded → 43 selected.")
    table(p, 14, 3, [
        ["Feature(s)", "What we saw", "Decision", "Why", "CV AP before → after"],
        ["Educational special needs", "98.8% are zero", "Drop", "Near-constant; no AP loss", "0.8250 → 0.8253"],
        ["Nacionality / International", "Encoded |r| = 1", "Drop both", "Duplicated information", "0.8250 → 0.8252"],
        ["Passed/enrolled ratio", "Counts mix load and progress", "Create approved / max(enrolled,1)", "Normalise study load", "0.8254 → 0.8255"],
        ["Without-evaluation ratio", "93.1% of raw counts = 0", "Create count / max(enrolled,1)", "Normalise non-participation", "0.8254 → 0.8246"],
        ["Nominal codes", "9 original coded fields; rare levels", "One-hot; pool levels <1%", "Codes have no numeric order", "Baseline 0.8250; not isolated"],
        ["Numeric fields", "Different scales; L1 penalty", "Median impute + StandardScaler", "Comparable linear penalties", "Baseline 0.8250; not isolated"],
    ], 10, [0.39] + [0.41] * 6)
    source(p, 14, 4, f"{W2}, In[6, 10, 12, 14–15, 17–18]. Scores are training CV; encoding/scaling not separately ablated.")
    table(p, 15, 3, [
        ["Method", "Features kept", "Main features removed", "CV Dropout AP"],
        ["All features / MI k=all", "96", "None", "0.8244 ± 0.0253"],
        ["MI SelectKBest, k=60\n(reduced alternative)", "60", "Credited units, GDP, inflation + 33 dummies", "0.8223 ± 0.0263"],
        ["L1 SelectFromModel, C=0.1", "43", "Without-evaluation ratio, inflation + 51 dummies", "0.8224 ± 0.0254"],
    ], 10.8, [0.38, 0.41, 0.48, 0.48])
    box(p, 15, 5, "Our final choice and why\nL1 keeps 43 of 96 columns and stays within the pre-set 0.002 AP tolerance. It retains named features and the passed/enrolled ratio. Cost: macro-F1 falls from 0.6342 to 0.6183. The MI rule retains all 96; k=60 is its best reduced alternative.", 13, True)
    source(p, 15, 6, f"{W2}, In[22–25] and §4.4. Selector setting frozen before Week 3 model comparison.")
    tuning_rows = [["Model", "Search", "Parameters searched", "Best parameters", "CV before", "CV after", "Time"]]
    ranges = ["T 150/250/400; depth 5/10/20/∞; leaf 1/2/4/8; mf sqrt/.5/1; cw none/balanced", "T 100/200/300; lr .03/.05/.1; depth 1/2/3; sub .7/.85/1; leaf 1/5/10", "T 126/252/504; lr .02/.05/.1; depth 2/3/4/5; sub,mf .7/.85/1; child 1/3/5/10; λ .1/1/5/10"]
    best = ["T=250; depth=10; leaf=1; mf=sqrt; cw=none", "T=300; lr=.05; depth=2; sub=.85; leaf=1", "T=504; lr=.05; depth=2; sub=.7; mf=.7; child=1; λ=.1"]
    for i, row in enumerate(results["tuning"]):
        tuning_rows.append([row["model"], "Random\n50 × 5", ranges[i], best[i], f"{row['pre_cv_mean']:.4f}\n± {row['pre_cv_sd']:.4f}", f"{row['post_cv_mean']:.4f}\n± {row['post_cv_sd']:.4f}", f"{row['tuning_seconds']:.1f}s"])
    table(p, 16, 3, tuning_rows, 8.4, [0.4, 0.75, 0.75, 0.75])
    p.slides[15].shapes[4].top = Inches(3.84)
    box(p, 16, 4, "CV: StratifiedKFold(5, shuffle=True, random_state=42). Scoring: Dropout-vs-rest AP.\nT=trees; mf=feature/column fraction; sub=row fraction; cw=class weight. Times are recorded Week 3 searches. Inner early stopping suggested 252 rounds; CV uses fixed round counts.", 10.5)
    p.slides[15].shapes[5].top = Inches(4.72)
    source(p, 16, 5, f"{W3}, In[11–16]; {EVIDENCE}, In[7]. Full candidate lists in source notebook.", 9)
    table(p, 17, 3, [
        ["What we tried", "What happened, with a number", "What we changed, and why"],
        ["PCA after L1: retain 90% variance", "43 features → 16 components; CV AP 0.8224 → 0.7842 (−0.0382)", "Rejected PCA: worse AP and loss of named-feature interpretation."],
        ["Add both workload ratios to fixed LR", f"CV ΔAP −0.0006; held-out ΔAP {bootstrap['delta_ap']:+.4f}, CI includes zero", "Kept a controlled comparison; report no clear gain rather than ranking by a single split."],
        ["Transfer LR-based L1 selector to XGBoost", "Removing selection raises CV AP 0.8339 → 0.8390 (+0.0051)", "Keep the original comparison frozen; treat selector–model interaction as future validation work."],
    ], 11, [0.4, 0.75, 0.75, 0.75])
    source(p, 17, 4, f"{W2}, In[27]; {W3}, In[22]; {EVIDENCE}, In[8–9].")
    table(p, 18, 3, [
        ["Member", "Role", "What they built", "Where to find it", "Presents"],
        ["Kim Yuriy\n26MD0634", "Feature Engineer", "Feature engineering, shared Pipeline, scorers and LR baseline", "Week2; Week3 In[1–10]; commit 7b36994", "3–5"],
        ["Baisholanov Alibek\n26MD0632", "Modelling Lead", "RF, GB, XGB searches: 50 candidates each; early stopping", "Week3 In[11–16]; commit 54b6969", "9, 11"],
        ["Baisholanov Alibek\n26MD0632", "Deployment Lead", "Streamlit form, batch CSV, saved Pipeline, SHAP and backup", "Week4/Alibek; commits 0cc0a92, be40db2", "9, 11"],
        ["Seidazym Aknur\n26MD0372", "Report & Evaluation", "Unified table, confusion analysis, SHAP, conclusions and PDF", "Week3 In[17–22]; commit b7f4999", "6–8, 10"],
    ], 10, [0.38] + [0.6] * 4)
    source(p, 18, 4, "Signed Week 3 contribution forms and commits; " + REPO + "/graphs/contributors", 9)
    table(p, 19, 3, [
        ["Tool", "Request example", "Assistance used", "Validation performed"],
        ["ChatGPT / Codex", "Implement a Streamlit interface around the fitted Week 3 Pipeline.", "App and inference implementation; debugging, CSV handling and deployment instructions.", "13 tests; fresh-artifact parity; actual browser form, CSV, download and SHAP checks."],
        ["ChatGPT / Codex", "Complete the planned bootstrap and distinct component ablations.", "Analysis code and generation of figures, result tables and reproducibility materials.", "Executed fixed split/CV; raw results saved; deployed probabilities match Week 3 artifact."],
        ["ChatGPT / Codex", "Prepare the final report and fill the supplied slide template from recorded results.", "Draft wording, document layout and slide assembly.", "Numbers linked to notebook outputs; sources checked; exported pages visually inspected."],
    ], 10, [0.42, 0.72, 0.72, 0.72])
    p.slides[18].shapes[4].top = Inches(3.85)
    p.slides[18].shapes[4].height = Inches(0.85)
    box(p, 19, 4, "Assistance covered implementation, analysis and drafting. Verification used executed notebooks, model parity checks, tests, source checks and visual review.", 12)
    runtime = sum(row["evaluation_seconds"] for row in models.values())
    ablation_runtime = sum(row["evaluation_seconds"] for name, row in ablations.items() if name != "Full pipeline")
    table(p, 20, 3, [
        ["Slide", "Result / plot", "Notebook", "Cell", "Re-run"],
        ["4", "Dataset / split", "Week4 Evidence", "In[2]", "<1s to display"],
        ["5", "Ratio plot / CV", "Week4 Evidence; Week2", "In[4]; In[15–20]", "<1s to display"],
        ["6", "Four-model comparison", "Week4 Evidence", "In[5–6]", f"{runtime:.1f}s fits/CV"],
        ["7", "Component ablations", "Week4 Evidence", "In[9]", f"{ablation_runtime:.1f}s fits/CV"],
        ["8", "Global SHAP", "Week4 Evidence", "In[10]", "<1s to display"],
        ["10", "Confusion / failure", "Week4 Evidence", "In[12–14]", "<1s to display"],
    ], 9.8, [0.39] + [0.4] * 6)
    versions = results["provenance"]["versions"]
    p.slides[19].shapes[4].height = Inches(3.6)
    p.slides[19].shapes[5].height = Inches(3.45)
    box(p, 20, 5, f"To reproduce\nWeek4/analysis/\ngenerate_evidence.py\n\nSeed 42; stratified 80/20 split; 5 stratified folds\nPython {versions['python']}\nscikit-learn {versions['scikit-learn']}\nXGBoost {versions['xgboost']}\nSHAP {versions['shap']}\n\nWeek4 Evidence =\nTeam19_Week4_\nEvidence.ipynb", 10.8, True)
    reference_text = []
    for ref in references[:6]:
        authors = {1: "Realinho et al.", 2: "Realinho et al.", 3: "Martins et al.", 4: "Delen", 5: "Chen & Guestrin", 6: "Lundberg & Lee"}[ref["id"]]
        ending = "doi:" + ref["doi"] if ref.get("doi") else ref["url"]
        publication = {1: "UCI Dataset", 2: "Data 7(11), 146", 3: "Applied Sciences 13(8), 4702", 4: "Decision Support Systems 49(4), 498–506", 5: "KDD, 785–794", 6: "NeurIPS 30, 4765–4774"}[ref["id"]]
        reference_text.append(f"[{ref['id']}] {authors} ({ref['year']}). {ref['title']}. {publication}. {ending}")
    reference_shape = box(p, 21, 3, "\n".join(reference_text), 11.4)
    reference_shape.height = Inches(3.65)
    speaker_notes = build_notes(results, public_url)
    for slide, text in speaker_notes.items():
        notes(p, slide, text)
    for master in p.slide_masters:
        for owner in [master] + list(master.slide_layouts):
            for shape in owner.shapes:
                if shape.has_text_frame:
                    for paragraph in shape.text_frame.paragraphs:
                        for run in paragraph.runs:
                            run.text = run.text.replace("Team [number]", "Team 19")
    for i, slide in enumerate(p.slides, 1):
        for shape in slide.shapes:
            text = shape.text if shape.has_text_frame else "\n".join(cell.text for row in shape.table.rows for cell in row.cells) if shape.has_table else ""
            if "[Name" in text or "[Paste" in text or "[ ]" in text or "[https" in text or "[__" in text:
                raise ValueError(f"Unfilled template text on slide {i}")
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    for run in paragraph.runs:
                        match = re.search(r"https://\S+", run.text)
                        if match:
                            run.hyperlink.address = match.group().rstrip(".;")
    p.core_properties.title = "Student Dropout and the First-Semester Learning Profile"
    p.core_properties.subject = "Team 19 — MSc Machine Learning — Week 4"
    p.core_properties.author = "Baisholanov Alibek; Kim Yuriy; Seidazym Aknur"
    p.core_properties.keywords = "student dropout, first-semester ratios, XGBoost, SHAP"
    p.save(OUTPUT)
    write_speaker_file(speaker_notes)
    print(json.dumps({"pptx": str(OUTPUT), "slides": len(p.slides), "public_url": public_url, "notes": str(HERE / "speaker_notes.md")}, indent=2))


def build_notes(results, public_url):
    interval = results["ratio_comparisons"]["Logistic Regression"]["test_bootstrap"]
    return {
        1: "Team 19. Title slide before the timer starts. Check the live application and the local HTML backup before presenting.",
        2: "Timing plan: 7 minutes 30 seconds of prepared material plus 30 seconds for transitions. Yuriy: 2m30s. Aknur: 2m30s. Alibek: 2m30s. E1–E9 are Q&A evidence, not timed presentation slides.",
        3: "Yuriy — 60 seconds.\nOur question is narrow: do two workload-normalised first-semester ratios improve Dropout average precision for a fixed Logistic Regression pipeline? Four passes from four units and four from eight mean different things, even though the raw passed count is the same. We retain all three outcomes and isolate the ratios while holding the split, preprocessing and selector rule fixed. We also ask whether the effect persists for XGBoost, and what happens without first-semester academic information. This question is unchanged from our proposal. The intended use is to support a conversation with a student. It is not an automatic decision about that student.",
        4: "Yuriy — 35 seconds.\nThe UCI data contain 4,424 students and 36 original predictors, with no missing cells or duplicate rows in this CSV. Dropout is 32 percent, Enrolled 18 percent and Graduate 50 percent. We use a stratified 80/20 split: 3,539 training and 885 test records. To keep a first-semester setting, we exclude all six second-semester fields and two financial-status fields with uncertain recording dates. The labels describe eventual outcomes; the data do not supply withdrawal dates.",
        5: "Yuriy — 55 seconds.\nWe divide passed units and units without evaluations by enrolled units, clipped at one. A zero-enrolment flag is present in both arms. The plots show training distributions before and after this change. After the initial cleaning, adding both ratios changed LR cross-validation AP from 0.8254 to 0.8244. That is already a reason to avoid claiming that feature engineering necessarily helps. Later, with the final frozen selector, we test the paired raw-versus-ratio comparison on the holdout and bootstrap its uncertainty. The selector keeps the passed/enrolled ratio but removes the without-evaluation ratio. Aknur will show the model comparison.",
        6: "Aknur — 45 seconds.\nWe compare Logistic Regression, Random Forest, Gradient Boosting and XGBoost. Every non-baseline model receives 50 random configurations evaluated in the same five stratified folds. XGBoost has the highest mean CV Dropout AP, 0.8339, versus 0.8224 for LR. We therefore deploy XGBoost. On this particular holdout, LR actually has the higher Dropout AP, 0.8325 versus 0.8282. We report that difference and do not switch models after seeing the test results. Macro F1 and MCC also show that winning the primary ranking metric does not mean winning every classification metric.",
        7: "Aknur — 40 seconds.\nEach ablation removes one component. Parameters are fixed except in the default-parameter arm, which removes tuning. Academic information matters much more than the two ratios: removing all first-semester academic fields lowers CV AP by 0.2024. Default XGBoost parameters lose 0.0306. Removing the LR-based selector improves CV by 0.0051, so selection trades compactness for some tree-model performance. We preserve the original comparison and treat a model-specific selector as a next experiment. The two ratio arms differ by only about 0.0015 CV AP.",
        8: "Aknur — 35 seconds.\nSHAP ranks the passed/enrolled ratio first, followed by age and the passed count. Lower progress tends to raise the Dropout score; higher age is associated with higher scores in this sample. These are descriptions of the fitted model, not causal effects. Crucially, a high SHAP rank does not prove that adding the ratio improves predictive accuracy. The ratio is correlated with counts and grades, so the model can use it strongly while obtaining similar information without it. Alibek will demonstrate one prediction.",
        9: f"Alibek — 120 seconds including interaction.\nOpen {public_url} in a prepared browser tab. Select Low first-semester progress, record 2253. Say: This historical held-out record has five enrolled units, no passed units and a zero first-semester grade. The remaining fields are visible in the form. Click Predict outcome. Say: The output is a three-class distribution; Dropout is 99.7 percent for this record, whose recorded outcome is Dropout. Scroll to the waterfall. Say: Red effects raise the model's Dropout raw score. The zero passed/enrolled ratio adds 1.076 raw-score units and the unknown mother's-qualification category adds 0.625. These are not percentage-point effects. The second category is an observed association, not an explanation of why the student left.\nIf time permits, choose Strong first semester, later dropout, record 2117 and predict. Say: The model predicts Graduate with 92.6 percent although this student later dropped out. A strong first semester does not rule out later difficulties.\nIf the site fails, open Week4/Alibek/demo_backup.html. Explicitly identify it as saved outputs for four examples; it does not infer on new inputs. Do not substitute a screenshot for an interactive live app while the site is working.",
        10: "Aknur — 30 seconds.\nThe confusion matrix shows the main weakness: only 36 of 159 Enrolled cases are classified correctly. Fifty-three are predicted Dropout and seventy Graduate. The failure we just saw, record 2117, passed all eight first-semester units but later dropped out. We cannot infer the reason for that later outcome. No cohort or withdrawal dates are supplied, so a future evaluation should use time-stamped data and a later-cohort holdout, with course-level audits.",
        11: f"Alibek — 30 seconds.\nOur answer is that the two ratios do not show a clear, stable improvement for fixed Logistic Regression. Held-out AP increases by {interval['delta_ap']:.4f}, but the 95 percent paired-bootstrap interval runs from {interval['ci_lower']:.4f} to {interval['ci_upper']:.4f} and includes zero. Only two of five CV folds improve. First-semester academic evidence is valuable; the incremental benefit of these two ratios is small and uncertain. The app and code links are on this slide. We are ready for questions.",
        12: "Not presented. E1–E9 are evidence for the instructor and Q&A.",
        13: "Q&A evidence. The Pipeline encapsulates imputation, encoding/scaling, selection and the model. All learned steps fit within each training fold. Forty-three selected columns reach the final XGBoost model. The screenshot shows the executed evidence notebook cell and the actual estimator diagram.",
        14: "Q&A evidence. Week 2 training-CV scores accompany each independently tested decision. Encoding and scaling are documented baseline components, not separately measured ablations; do not invent before-and-after numbers for them. Raw numeric correlations did not exceed 0.90; high correlations were found after encoding. Preserve the recorded dataset spelling Nacionality.",
        15: "Q&A evidence. MI's rule-selected option is k=all. k=60 is its best reduced alternative, not the final selected method. L1 C=0.1 keeps 43 columns within the pre-set AP tolerance of 0.002 but lowers macro F1. The selector hyperparameter is frozen across Week 3 comparisons, although its fitted support can change by fold and ratio arm.",
        16: "Q&A evidence. Each search evaluates 50 candidates × 5 folds = 250 CV fits, not 50 total fits. Reported times are from the executed Week 3 notebook. The XGBoost search explores 126, 252 and 504 rounds after an inner training-only early-stopping demonstration found 252; early stopping is disabled during the subsequent outer CV fits. The holdout does not choose the round count or best candidate.",
        17: "Q&A evidence. These are unsuccessful or limiting results, not abandoned values hidden from the report. PCA hurts LR AP, the ratio gain is uncertain, and the L1 selector inherited from LR is not best for XGBoost. The no-selector ablation is descriptive and does not retrospectively replace the preselected deployed configuration.",
        18: "Q&A evidence. Roles follow the signed Week 3 forms and Git history. Alibek has both modelling and deployment responsibilities in this three-person team. Any member may answer questions about any part. The table records concrete earlier contributions rather than assigning ownership from commit authorship alone.",
        19: "Q&A evidence. Disclose the actual scope of AI assistance: implementation, analysis checks and drafting/assembly. Do not state that AI was used only for conceptual help or debugging, and do not reproduce signatures certifying that statement. Each member should personally review the submitted materials and be able to explain the methods and results.",
        20: "Q&A evidence. In[n] denotes the execution count displayed in Team19_Week4_Evidence.ipynb, rather than the physical JSON-cell position. The evidence notebook loads saved results and figures; generate_evidence.py regenerates the fixed-split fits/CV and all figures. Search runtimes are separately recorded in E4. Package versions and hashes are in results.json and model metadata.",
        21: "References. Full citations and source URLs are also in Week4/references.json and the technical report. Dataset, modelling methods and SHAP sources are cited using the same numbering.",
    }


def write_speaker_file(speaker_notes):
    parts = ["# Team 19 — presentation notes", "Prepared talk: 7 min 30 s, plus 30 s for slide and speaker transitions. Q&A: 5 min.", "| Speaker | Slides | Planned speaking time |", "|---|---|---|", "| Kim Yuriy | 3–5 | 2 min 30 s |", "| Seidazym Aknur | 6–8, 10 | 2 min 30 s |", "| Baisholanov Alibek | 9, 11 | 2 min 30 s |", "Slides E1–E9 remain in the submitted deck but are not part of the timed talk."]
    for slide, text in speaker_notes.items():
        parts += [f"## Slide {slide}", text]
    parts += ["## Rehearsal and demonstration", "- Open the public application before the presentation and wake it if needed.", "- Use record 2253 for the main demonstration and 2117 for the failure case.", "- Keep Week4/Alibek/demo_backup.html on the presentation computer and test it offline.", "- Test the public URL from a different physical device and network before submission.", "- Check that the three speakers finish within 8 minutes, including transitions."]
    (HERE / "speaker_notes.md").write_text("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    build()
