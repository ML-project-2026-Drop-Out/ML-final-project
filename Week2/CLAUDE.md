# Team 19 — Week 2: Feature Engineering Report + Pipeline Notebook

This folder is for the **Week 2 deliverable** of the MSc Machine Learning group project (Team 19).
I am Yuriy Kim, the team's **Feature Engineer** — this week's deliverable is mainly my responsibility.
The dataset CSV is in this folder. Notebook text (markdown) must be written in **English**.

---

## 1. Deliverable (hard requirements)

- File: **`Team19_Week2_FeatureEngineering.ipynb`** + a **PDF export** of the same notebook.
- Must run **top-to-bottom without errors in a fresh kernel** (Kernel > Restart & Run All).
  Verify with: `jupyter nbconvert --to notebook --execute --inplace Team19_Week2_FeatureEngineering.ipynb`
- **The final cell** must contain a fully constructed and tested sklearn `Pipeline` object.
- **All preprocessing must be inside the Pipeline.** No standalone `scaler.fit()`, `encoder.fit()`,
  `imputer.fit()`, `selector.fit()` outside a Pipeline (−15 marks if violated — the most expensive mistake).
- The notebook is both the engineering workspace **and the decision log**: after every step, a markdown
  cell states whether the step improved / maintained / worsened the baseline CV score, **with the numbers**.
- Late penalty: 20% per 24 h.

## 2. Project context (from our Week 1 proposal)

**Title:** Student Dropout and the First-Semester Learning Profile

**Team & roles**
- Baisholanov Alibek — Modelling & Deployment Lead (LR, RF, tuning/CV, SHAP, Streamlit app)
- **Kim Yuriy — Feature Engineer (feature engineering, selection, Pipeline construction)**
- Seidazym Aknur — Report Lead + Evaluation (GB, XGBoost, evaluation, report)

**Research question:** On the UCI student-outcome dataset, does adding first-semester
*approved/enrolled* and *without-evaluations/enrolled* ratios to a fixed multinomial Logistic Regression
pipeline improve held-out **Dropout-class average precision (AP)** over the same pipeline with raw counts?

Supporting questions (later weeks): (1) does the gain persist for tree ensembles? (2) how much performance
is lost when all first-semester academic fields are omitted?

**Dataset:** "Predict Students' Dropout and Academic Success", UCI id 697
(https://archive.ics.uci.edu/dataset/697). 4,424 rows, 37 columns (36 predictors + `Target`).
No missing cells, no duplicate rows. CSV from UCI is **`;`-separated**.
Classes: Dropout 1,421 (32.12%), Enrolled 794 (17.95%), Graduate 2,209 (49.93%). All three classes kept.

**Committed methodology (must stay consistent with the proposal):**
- Stratified **20% hold-out test set**, `random_state=42`, split **first**, before any exploration/modelling.
  The test set is **never** used to select features, models or parameters.
- CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training set only.
- **Primary metric: Dropout-vs-rest average precision** (computed from `predict_proba` for the
  `Dropout` class). Also report macro-F1 as a secondary number where cheap.
- Baseline estimator for all Week 2 comparisons: multinomial `LogisticRegression` (default params,
  raise `max_iter`, e.g. 2000).
- PCA was **not planned** (destroys named features needed for interpretation/SHAP) — see §4.5 for what
  the rubric still requires.

## 3. Features

### 3.1 Columns excluded from the main experiment (8) → 28 raw predictors remain
- All six **2nd-semester** fields (`Curricular units 2nd sem (credited|enrolled|evaluations|approved|grade|without evaluations)`)
  — observed later than semester 1; would leak information the early-warning setting doesn't have.
- `Debtor`, `Tuition fees up to date` — recording time unclear (possible leakage).

### 3.2 The 28 raw predictors (names as in the UCI CSV — **check actual header first**;
some versions have `Nacionality` misspelled and `Daytime/evening attendance\t` with a trailing tab →
strip whitespace from column names at load time)

- **Nominal codes → one-hot:** `Marital status`, `Application mode`, `Course`, `Previous qualification`,
  `Nacionality`, `Mother's qualification`, `Father's qualification`, `Mother's occupation`,
  `Father's occupation`. (Ordinal coding would impose a false order.) Qualification/occupation codes have
  many rare levels — consider `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=...)`
  and justify the threshold.
- **Binary (0/1, keep as-is, can pass through or be scaled):** `Daytime/evening attendance`, `Displaced`,
  `Educational special needs`, `Gender`, `Scholarship holder`, `International`.
- **Numeric:** `Application order`, `Previous qualification (grade)`, `Admission grade`,
  `Age at enrollment`, `Curricular units 1st sem (credited)`, `(enrolled)`, `(evaluations)`,
  `(approved)`, `(grade)`, `(without evaluations)`, `Unemployment rate`, `Inflation rate`, `GDP`.

### 3.3 Engineered features (the core of our research question)
- `ratio_approved_1st = approved_1st / max(enrolled_1st, 1)`
- `ratio_without_eval_1st = without_evaluations_1st / max(enrolled_1st, 1)`
- `zero_enrolled_1st = (enrolled_1st == 0)` flag — 180 students have zero enrolled units.
  The flag goes into **both** comparison arms (raw and ratio) so that only the ratios differ.

Motivation: 4/4 and 4/8 approved units both show "4 approved"; raw counts confound workload with
performance. Ratios express progress relative to load.

These must be computed **inside the Pipeline** (e.g. a `FunctionTransformer` or a small custom
`BaseEstimator, TransformerMixin` as the first step) so the saved Pipeline works on raw input in the
Streamlit app later.

## 4. Notebook structure and grading rubric (100 pts)

### 4.0 Setup
Imports, seeds, load CSV, clean column names, `X`/`y` split, drop the 8 excluded columns,
stratified train/test split (20%, seed 42). Define the Dropout-AP scorer, e.g.:

```python
def dropout_ap(estimator, X, y):
    idx = list(estimator.classes_).index("Dropout")
    return average_precision_score((y == "Dropout").astype(int), estimator.predict_proba(X)[:, idx])
```
Write a helper `cv_score(pipeline)` that returns mean ± SD over the 5 folds; use it for every comparison.
Keep a running results table (DataFrame) that every step appends to.

### 4.1 Feature Summary Table — 10 pts (near the START of the notebook)
Markdown table: **every one of the 36 original predictors**, decision (keep as-is / transform / encode /
remove), and a **dataset-specific** one-sentence justification referencing observed data properties or
expected model behaviour. Generic text ("encoded because categorical") loses marks. Include the 8 removed
columns with their leakage reasoning. Also list the 3 engineered features.

### 4.2 Variance & Correlation Analysis — 15 pts
- Near-zero variance: identify on **X_train** (pandas `.var()`, dominant-category share via
  `value_counts(normalize=True)`; don't `fit` sklearn transformers outside a Pipeline). Likely candidates:
  `Educational special needs`, `International`, `Nacionality`, `... (without evaluations)` — verify.
  Document a decision for each.
- Correlation matrix on **X_train** numeric columns (heatmap + list of pairs with |r| > 0.90).
  Expected: enrolled/evaluations/approved/credited 1st-sem counts, `Nacionality`↔`International` — verify.
  For **each** pair: drop one / combine / keep both, with reasoning (and ideally a CV check).
- Show code and output. If no pairs exceed 0.90, say so — the process is graded, not the outcome.
- The chosen removals must be implemented **inside the Pipeline** (e.g. `VarianceThreshold` and/or a
  custom correlation-filter transformer, or dropping columns via the ColumnTransformer).

### 4.3 Feature Engineering Steps — 20 pts
At least 2 new features/transformations, **each followed by a CV comparison and a written impact
discussion**. Planned sequence (all with the fixed LR pipeline):
1. Baseline: 28 raw predictors + `zero_enrolled_1st` flag
2. + `ratio_approved_1st`
3. + `ratio_without_eval_1st`
4. Both ratios (the full "ratio arm")
Optional extra step if data supports it (e.g. log/skew transform of `Age at enrollment`, binning, an
interaction) — only if motivated by an observed pattern. Missing CV comparison: −8; each step without
written evaluation: −5.

### 4.4 Feature Selection (exactly 2 methods) — 20 pts
Methods from the proposal:
- **A:** `SelectKBest(mutual_info_classif)` (fix `random_state=42` via `functools.partial`), choose `k`
  by training CV.
- **B:** L1-based `SelectFromModel(LogisticRegression(penalty="l1", solver="saga", C=...))`.
For each method: features selected, features removed, CV score. Present a **side-by-side comparison
table** (method | #features | selected | removed | CV Dropout AP mean ± SD). Then document the **final
feature set** and the total number of features entering the model, with reasoning. Selectors operate
inside the Pipeline (post-ColumnTransformer). Per the proposal, the selector rule chosen here is frozen
for the paired raw/ratio runs in later weeks.

### 4.5 Dimensionality Reduction — 15 pts
- If **≤ 20 features after selection**: state this explicitly with the count → full marks (N/A).
- If **> 20** (likely after one-hot encoding!): PCA fitted on **X_train only** (inside a Pipeline),
  plot explained-variance ratio (cumulative), mark the 90% threshold, report CV impact, and explain why
  the final pipeline still keeps named features (interpretability / SHAP). PCA before splitting: −8.
- In either case, produce a **2D t-SNE** (sklearn) or UMAP plot of the preprocessed X_train coloured
  by class, with a written interpretation of separability (expect Dropout vs Enrolled overlap).

### 4.6 sklearn Pipeline Construction — 20 pts (FINAL CELL)
One self-contained preprocessing + model object:
```
Pipeline([
  ("features",  <ratio/flag feature constructor>),
  ("preprocess", ColumnTransformer([
        ("num", Pipeline([SimpleImputer(strategy="median"), StandardScaler()]), numeric_cols),
        ("cat", Pipeline([SimpleImputer(strategy="most_frequent"), OneHotEncoder(...)]), nominal_cols),
        ("bin", <imputer (+ optional scaler)>, binary_cols),
  ])),
  ("filter",   <variance / correlation filter>),
  ("select",   <chosen selector from 4.4>),
  ("model",    LogisticRegression(max_iter=2000)),   # placeholder estimator
])
```
- Imputers are required even though there are no NaNs (the Streamlit app must tolerate incomplete input).
- Fit on `X_train`, call `.predict()` on `X_test`, **print `X_train` and `X_test` shapes before and
  after transformation** (e.g. `pipe[:-1].transform(...)`) and confirm they match in column count.
- Missing ColumnTransformer: −10; not tested with `.fit()`/`.predict()`: −5.
- Do **not** report test-set scores as a selection criterion; at most a sanity-check prediction.
- Optionally save with `joblib.dump(pipe, "team19_week2_pipeline.joblib")` for Alibek's app.

## 5. Self-assessment checklist (from the guide)
- [ ] Markdown summary table: every feature, decision, specific justification
- [ ] Near-zero variance features identified, decision per feature
- [ ] Correlation matrix computed, pairs |r| > 0.90 identified
- [ ] Each high-correlation pair: drop / combine / keep — with reasoning
- [ ] ≥ 2 features created/transformed with domain- or data-driven justification
- [ ] CV score change reported after **every** engineering step
- [ ] Exactly 2 selection methods applied and compared
- [ ] Comparison: features selected, removed, CV score per method
- [ ] Final feature set + total number of features documented
- [ ] PCA (if > 20 features) with explained-variance plot + 90% threshold, fitted on X_train only; or ≤ 20 documented
- [ ] 2D t-SNE/UMAP with written interpretation
- [ ] Imputer, scaler, encoder, selector all inside the Pipeline; ColumnTransformer used
- [ ] Pipeline fitted on X_train, applied to X_test, both shapes printed
- [ ] Pipeline is the final cell; Restart & Run All passes
- [ ] File named `Team19_Week2_FeatureEngineering.ipynb` + PDF export

## 6. Working rules for Claude Code
- Inspect the CSV first (separator, exact column names, dtypes, class counts) and confirm they match §2.
- **Never invent numbers** in markdown. Every number in the text must come from an executed cell output;
  write interpretation cells after running the code.
- Never touch `X_test`/`y_test` before §4.6. All analysis plots/statistics use `X_train`.
- Fix all random seeds to 42.
- Keep the notebook readable: one idea per section, a short markdown "Decision" cell after each result.
- Execute the whole notebook with nbconvert before declaring it done. For the PDF:
  `jupyter nbconvert --to webpdf --allow-chromium-download ...` or `--to pdf` (needs LaTeX).
- If something in the data contradicts the proposal (e.g. a planned feature hurts CV), report it honestly
  in the notebook rather than hiding it — the grade rewards justified decisions, not positive results.
