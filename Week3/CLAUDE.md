# Team 19 — Week 3: Modelling, Tuning & Interpretability Notebook

This folder is for the **Week 3 deliverable** of the MSc Machine Learning group project (Team 19).
Task brief: `Week3_task_Modelling_Template_students.pdf` (this folder). Week 2 work: `../Week2/`
(notebook `Team19_Week2_FeatureEngineering.ipynb` and its `CLAUDE.md`). Dataset: **`../data.csv`**.
Notebook text (markdown) must be in **English**. Weight: **10% of the final grade**. Late penalty (from the main
guide): 20% per 24 h.

---

## 1. Two submissions

### 1.1 Team modelling notebook (graded /100)
- **`Team19_Week3_Modelling.ipynb`** + a **PDF export** of it (`Team19_Week3_Modelling.pdf`).
- Must pass **Kernel > Restart & Run All** in a fresh kernel. Verify with:
  `jupyter nbconvert --to notebook --execute --inplace Team19_Week3_Modelling.ipynb`
  PDF: `jupyter nbconvert --to webpdf --allow-chromium-download Team19_Week3_Modelling.ipynb` (or `--to pdf`, needs LaTeX).
- **All models go inside the Week 2 Pipeline** (same `features → preprocess → select` steps; only the `model`
  step changes). Tuning also happens on the whole Pipeline (param names `model__...`).
- **At least 4 models:** 1 linear baseline + 2 intermediate + 1 advanced (XGBoost or Stacking).

### 1.2 Individual Contribution Form (each student separately — NOT a team file)
- PDF named **`Student_surname_name_project_number_Week3_Contribution.pdf`**
  (e.g. `Kim_Yuriy_<project_number>_Week3_Contribution.pdf` — ask the user for the project number).
- Must describe the student's **own technical contributions** to Week 1 (which parts of the proposal),
  Week 2 (which engineering steps, which pipeline code) and Week 3 (which models, which tuning).
- Must be **signed and approved by all team members**, ending with every member's name + signature.
  A member who did not participate must be identified with well-documented proof.
- **Missing this form = 0 for the whole Week 3 grade for that student**, no exceptions.
- Claude may draft wording, but the facts about who did what must come from the user — never invent them.

---

## 2. Project context (fixed in Weeks 1–2 — stay consistent)

**Title:** Student Dropout and the First-Semester Learning Profile

**Team & roles (from the Week 1 proposal)**
- Baisholanov Alibek — Modelling & Deployment Lead (LR, RF, tuning/CV, SHAP, Streamlit app)
- Kim Yuriy — Feature Engineer (feature engineering, selection, Pipeline construction) — **the user**
- Seidazym Aknur — Report Lead + Evaluation (GB, XGBoost, evaluation, report)

**Research question:** does adding first-semester *approved/enrolled* and *without-evaluations/enrolled* ratios to a
multinomial Logistic Regression pipeline improve held-out **Dropout-class average precision (AP)** over the same
pipeline with raw counts? Supporting questions: (1) does the gain persist for tree ensembles? (2) how much is lost
without any first-semester academic fields? (Week 2 found the ratios give ΔAP ≈ 0 for LR on training CV.)

**Dataset:** UCI "Predict Students' Dropout and Academic Success" (id 697). 4,424 rows, 36 predictors + `Target`.
`;`-separated, starts with a BOM, `Daytime/evening attendance` has a trailing tab → load with
`pd.read_csv("../data.csv", sep=";", encoding="utf-8-sig")` then `df.columns = df.columns.str.strip()`.
**3-class classification**: Dropout 1,421 (32.1%), Enrolled 794 (17.9%), Graduate 2,209 (49.9%). Moderately imbalanced.

**Committed methodology**
- Stratified 20% hold-out test split, `random_state=42`, done first (train 3,539 / test 885).
  The test set is **never** used to choose models or hyperparameters — only for final evaluation.
- CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on train only. **Never `cv=5`** (rubric −8).
  Use the **same CV object** for every model, every pre-/post-tuning score and every search.
- **Primary metric: Dropout-vs-rest AP** (from `predict_proba` Dropout column). Secondary: macro-F1.
- All seeds = 42.

---

## 3. The Week 2 Pipeline to reuse (rebuild it in the Week 3 notebook — it must be self-contained)

No `.joblib` was saved in Week 2, so copy the code from `../Week2/Team19_Week2_FeatureEngineering.ipynb`
(cells 6, 17, 76): column lists `NOMINAL/BINARY/NUMERIC`, `EXCLUDED`, `REMOVED_S2`, and the
`FirstSemesterFeatures` transformer.

- **Excluded before anything (8, leakage):** all six `Curricular units 2nd sem (...)`, `Debtor`, `Tuition fees up to date`
  → 28 raw predictors in `X`.
- **Removed in Week 2 §2 (not passed to the ColumnTransformer):** `Educational special needs`, `Nacionality`,
  `International`, `Daytime/evening attendance`.

```python
Pipeline([
  ("features", FirstSemesterFeatures(ratio_approved=True, ratio_without_eval=True)),  # + zero_enrolled_1st flag
  ("preprocess", ColumnTransformer([
      ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), final_numeric),
      ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                                                 sparse_output=False))]), final_nominal),
      ("bin", SimpleImputer(strategy="most_frequent"), final_binary),
  ], remainder="drop", verbose_feature_names_out=False)),
  ("select", SelectFromModel(LogisticRegression(l1_ratio=1.0, solver="saga", C=0.1, max_iter=5000, random_state=42))),
  ("model", <estimator>),
]).set_output(transform="pandas")
```
- `final_numeric` = 12 remaining NUMERIC + `ratio_approved_1st`, `ratio_without_eval_1st`;
  `final_nominal` = 8 nominal (all except `Nacionality`); `final_binary` = `Displaced`, `Gender`,
  `Scholarship holder` + `zero_enrolled_1st`.
- After `select`: **43 named features** (96 encoded columns before). No PCA (it cost ΔAP −0.038 and kills SHAP names).
- The selector is **frozen** (proposal commitment) — do not tune `select__...`; tune only `model__...`.
- Week 2 reference CV for this pipeline + default LR: **Dropout AP 0.8224 ± 0.0254, macro-F1 0.6183**.
- Write a `make_pipeline(model)` helper that returns a fresh pipeline with the given model step, and use it for
  every model so the baseline and all others provably share the same Pipeline (rubric −5 otherwise).
- sklearn here is **1.9.1**: L1 LR is written `l1_ratio=1.0` (not `penalty="l1"`). Python is 3.14.

---

## 4. Required notebook content & grading (100 pts)

### 4.1 Baseline model — 10 pts
- `LogisticRegression` with **default parameters** (only raise `max_iter`, e.g. 2000) inside the Pipeline.
- Report all metrics (see 4.4). It is the benchmark all tuned models must beat.
- Deductions: not a simple linear model −5; incomplete metrics −5; outside the Pipeline −5.

### 4.2 Intermediate models ×2 — 20 pts
- Pick two of: Random Forest, Gradient Boosting, SVM, ElasticNet. **Plan: `RandomForestClassifier` (Alibek's role)
  and `GradientBoostingClassifier` (Aknur's role)** — both give TreeSHAP-friendly models.
- Each tuned with `GridSearchCV` or `RandomizedSearchCV` **on the whole Pipeline**, `cv=CV`, `scoring` = the Dropout-AP
  scorer (can pass a dict with macro-F1 too and `refit="dropout_ap"`), `n_jobs=-1`, `random_state=42`.
- For **each** tuned model report all four: **best params, pre-tuning CV score (default params, same Pipeline,
  same folds), post-tuning CV score (`best_score_`), tuning time** (`time.perf_counter()` around `.fit`).
  Missing pre-tuning score = cannot be assessed. Deductions: no tuning −8/model; no pre-tuning score −5/model;
  tuning outside Pipeline −5/model.
- Use `class_weight` as a tunable option (`None` / `"balanced"`) where available — relevant for the Enrolled class.

### 4.3 Advanced model — 15 pts
- **Plan: XGBoost (`XGBClassifier`) — Aknur's role in the proposal.** (Only XGBoost or sklearn Stacking count: −8 otherwise.)
- **Must demonstrate early stopping** (−5 if not). Practical recipe:
  1. Split `X_train` into inner fit/validation (stratified, seed 42 — never the test set).
  2. Fit `pipe[:-1]` on the inner fit part, transform the validation part.
  3. Fit the pipeline with `XGBClassifier(n_estimators=large, early_stopping_rounds=50, eval_metric="mlogloss")`
     passing `model__eval_set=[(Xval_transformed, yval)]`; report `best_iteration` and plot the
     train/validation loss curve (`evals_result()`).
  4. Use the found number of rounds (or a range around it) in the RandomizedSearchCV, with
     `early_stopping_rounds=None` inside the search (otherwise fit fails without `eval_set`).
- Tune it like the intermediates and report the same four elements (best params, pre/post CV, time).
- XGBoost needs integer labels → encode `y` once with `LabelEncoder` (Dropout=0, Enrolled=1, Graduate=2) and use the
  encoded target **for all models** so the scorer and class order are identical everywhere; keep `class_names` for display.
- If Stacking is used instead: document base learners and the meta-learner choice (−5 if not).

### 4.4 Evaluation metrics & unified table — 20 pts
- Classification metrics for **all** models: Accuracy, Precision, Recall, **F1 per class** (+ macro), ROC-AUC
  (multiclass OvR, macro), and **PR-AUC** (−10 if absent). PR-AUC = Dropout AP (primary) + macro AP over the 3 classes.
- **One single comparison table: ALL models × ALL metrics, with 5-fold StratifiedKFold CV scores (mean ± SD) next to
  test scores** (−10 no unified table; −5 if CV and test not side by side). CV scores via `cross_validate` with a
  multi-metric scoring dict on the final (tuned) pipelines.
- Choose the **best model by CV Dropout AP**, not by test score; then report its test results.

### 4.5 SHAP analysis of the best model — 25 pts (largest block)
- Required plots for the best model: **(1) global beeswarm summary, (2) waterfall for one correctly classified student,
  (3) waterfall for one misclassified student** (−10 per missing plot).
- **Each plot followed by a written, domain-specific interpretation** (−8 per plot without one; −10 if it is purely
  statistical like "feature X has a high SHAP value"). Link to the student-dropout context, e.g. "few approved
  first-semester units and a low first-semester grade push the prediction towards Dropout, consistent with early
  academic disengagement", scholarship holders / tuition-related context, course effects, age at enrolment, etc.
- How: `Xt = best_pipe[:-1].transform(X_test)` (43 named columns) → `shap.TreeExplainer(best_pipe.named_steps["model"])`
  (or `LinearExplainer` if LR wins). Multiclass → explain the **Dropout class** (index 0) and say so. For XGBoost the
  SHAP values are in log-odds (margin) space — state that in the text.
- Pick the correct / incorrect instances deterministically (e.g. the true Dropout with highest P(Dropout), and a true
  Dropout predicted as Graduate/Enrolled, or vice versa) and print their key raw feature values.

### 4.6 Confusion matrix — 10 pts
- Best model on the test set, shown as a **seaborn heatmap** with class names (not a printed array, −5);
  optionally a row-normalized version too.
- Written interpretation of **specific failure patterns** (−5 if missing) — expected: Enrolled confused with both
  Dropout and Graduate (Week 2 t-SNE showed Enrolled has no region of its own); Course 171 students without a
  first-semester record are hard to classify.

### 4.7 Recommended (not graded this week, but in the proposal)
- Held-out test comparison of the **raw arm vs ratio arm** (`features__ratio_approved=False, features__ratio_without_eval=False`)
  for LR and for the best tree model — this answers the research question and supporting question (1).
  Keep it short and clearly labelled as a proposal follow-up.

---

## 5. Suggested notebook structure
0. Title, team, research question, section list
1. Setup: imports, seeds, load `../data.csv`, column groups, exclusions, split, label encoding, `CV`, scorers,
   `make_pipeline()`, results-collection helpers
2. Baseline — Logistic Regression (CV + test metrics)
3. Intermediate 1 — Random Forest (pre-tuning CV → search → best params, post CV, time)
4. Intermediate 2 — Gradient Boosting (same)
5. Advanced — XGBoost (early-stopping demo + curve → search → same reporting)
6. Tuning summary table (model | best params | pre-CV | post-CV | Δ | time)
7. Unified evaluation table (all models × all metrics, CV ± SD beside test) + choice of best model
8. Confusion matrix heatmap + failure-pattern discussion
9. SHAP: beeswarm → interpretation; correct waterfall → interpretation; incorrect waterfall → interpretation
10. (Optional) raw vs ratio arm on the test set
11. Conclusions

---

## 6. Self-assessment checklist (from the brief)
- [ ] Baseline is Logistic Regression inside the Week 2 Pipeline
- [ ] 2 intermediate models (RF / GB / SVM / ElasticNet) with full Pipeline integration
- [ ] Each intermediate model tuned with GridSearchCV / RandomizedSearchCV inside the Pipeline
- [ ] For each tuned model: best params, **pre-tuning CV**, post-tuning CV, tuning time
- [ ] XGBoost (or Stacking) as the advanced model; early stopping demonstrated (or base/meta learners documented)
- [ ] All metrics for all models: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC
- [ ] StratifiedKFold(5) — not the default `cv=5`
- [ ] Single table: all models × all metrics, CV beside test
- [ ] Confusion matrix as a seaborn heatmap
- [ ] SHAP beeswarm for the best model
- [ ] SHAP waterfall for a correct prediction + written interpretation
- [ ] SHAP waterfall for an incorrect prediction + written interpretation
- [ ] Every SHAP interpretation connects feature values to the dropout domain
- [ ] Restart & Run All passes; `Team19_Week3_Modelling.ipynb` + PDF exported
- [ ] Each student submits their own signed Contribution Form PDF

---

## 7. Environment notes
- Installed: Python 3.14.0, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, matplotlib 3.11.2, seaborn 0.13.2,
  joblib 1.6.0, jupyter 1.1.1, nbconvert 7.17.2.
- **Not installed: `xgboost`, `shap`** → `pip install xgboost shap` (ask first). Check that SHAP (and its `numba`
  dependency) import on Python 3.14; if not, report it to the user rather than silently switching approach.
- With `set_output(transform="pandas")`, XGBoost rejects feature names containing `[`, `]` or `<`; the current
  43 names are fine, but check if anything changes.
- Optionally `joblib.dump(best_pipe, "team19_week3_best_pipeline.joblib")` for Alibek's Streamlit app.

## 8. Working rules for Claude Code
- **Never invent numbers** in markdown. Every number in the text must come from an executed cell output — run the
  code first, then write the interpretation.
- Test set: only for final evaluation of already-chosen models. No model or hyperparameter choice based on it.
- Same CV folds, same scorer, same Pipeline for every model. Fix every `random_state` to 42.
- Keep tuning grids modest so Restart & Run All finishes in reasonable time (RandomizedSearchCV with ~20–40 iterations
  is fine); print the tuning time.
- One idea per section, a short markdown "Result / Decision" cell after each output.
- Report honestly if a tuned model does not beat the baseline or if the ratios don't help — justified decisions are
  graded, not positive results.
- Execute the whole notebook with nbconvert before declaring it done, then export the PDF.
