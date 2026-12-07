# Team 19 — presentation notes

Prepared talk: 7 min 30 s, plus 30 s for slide and speaker transitions. Q&A: 5 min.

| Speaker | Slides | Planned speaking time |

|---|---|---|

| Kim Yuriy | 3–5 | 2 min 30 s |

| Seidazym Aknur | 6–8, 10 | 2 min 30 s |

| Baisholanov Alibek | 9, 11 | 2 min 30 s |

Slides E1–E9 remain in the submitted deck but are not part of the timed talk.

## Slide 1

Team 19. Title slide before the timer starts. Check the live application and the local HTML backup before presenting.

## Slide 2

Timing plan: 7 minutes 30 seconds of prepared material plus 30 seconds for transitions. Yuriy: 2m30s. Aknur: 2m30s. Alibek: 2m30s. E1–E9 are Q&A evidence, not timed presentation slides.

## Slide 3

Yuriy — 60 seconds.
Our question is narrow: do two workload-normalised first-semester ratios improve Dropout average precision for a fixed Logistic Regression pipeline? Four passes from four units and four from eight mean different things, even though the raw passed count is the same. We retain all three outcomes and isolate the ratios while holding the split, preprocessing and selector rule fixed. We also ask whether the effect persists for XGBoost, and what happens without first-semester academic information. This question is unchanged from our proposal. The intended use is to support a conversation with a student. It is not an automatic decision about that student.

## Slide 4

Yuriy — 35 seconds.
The UCI data contain 4,424 students and 36 original predictors, with no missing cells or duplicate rows in this CSV. Dropout is 32 percent, Enrolled 18 percent and Graduate 50 percent. We use a stratified 80/20 split: 3,539 training and 885 test records. To keep a first-semester setting, we exclude all six second-semester fields and two financial-status fields with uncertain recording dates. The labels describe eventual outcomes; the data do not supply withdrawal dates.

## Slide 5

Yuriy — 55 seconds.
We divide passed units and units without evaluations by enrolled units, clipped at one. A zero-enrolment flag is present in both arms. The plots show training distributions before and after this change. After the initial cleaning, adding both ratios changed LR cross-validation AP from 0.8254 to 0.8244. That is already a reason to avoid claiming that feature engineering necessarily helps. Later, with the final frozen selector, we test the paired raw-versus-ratio comparison on the holdout and bootstrap its uncertainty. The selector keeps the passed/enrolled ratio but removes the without-evaluation ratio. Aknur will show the model comparison.

## Slide 6

Aknur — 45 seconds.
We compare Logistic Regression, Random Forest, Gradient Boosting and XGBoost. Every non-baseline model receives 50 random configurations evaluated in the same five stratified folds. XGBoost has the highest mean CV Dropout AP, 0.8339, versus 0.8224 for LR. We therefore deploy XGBoost. On this particular holdout, LR actually has the higher Dropout AP, 0.8325 versus 0.8282. We report that difference and do not switch models after seeing the test results. Macro F1 and MCC also show that winning the primary ranking metric does not mean winning every classification metric.

## Slide 7

Aknur — 40 seconds.
Each ablation removes one component. Parameters are fixed except in the default-parameter arm, which removes tuning. Academic information matters much more than the two ratios: removing all first-semester academic fields lowers CV AP by 0.2024. Default XGBoost parameters lose 0.0306. Removing the LR-based selector improves CV by 0.0051, so selection trades compactness for some tree-model performance. We preserve the original comparison and treat a model-specific selector as a next experiment. The two ratio arms differ by only about 0.0015 CV AP.

## Slide 8

Aknur — 35 seconds.
SHAP ranks the passed/enrolled ratio first, followed by age and the passed count. Lower progress tends to raise the Dropout score; higher age is associated with higher scores in this sample. These are descriptions of the fitted model, not causal effects. Crucially, a high SHAP rank does not prove that adding the ratio improves predictive accuracy. The ratio is correlated with counts and grades, so the model can use it strongly while obtaining similar information without it. Alibek will demonstrate one prediction.

## Slide 9

Alibek — 120 seconds including interaction.
Open https://projectmlteam19.streamlit.app/ in a prepared browser tab. Select Low first-semester progress, record 2253. Say: This historical held-out record has five enrolled units, no passed units and a zero first-semester grade. The remaining fields are visible in the form. Click Predict outcome. Say: The output is a three-class distribution; Dropout is 99.7 percent for this record, whose recorded outcome is Dropout. Scroll to the waterfall. Say: Red effects raise the model's Dropout raw score. The zero passed/enrolled ratio adds 1.076 raw-score units and the unknown mother's-qualification category adds 0.625. These are not percentage-point effects. The second category is an observed association, not an explanation of why the student left.
If time permits, choose Strong first semester, later dropout, record 2117 and predict. Say: The model predicts Graduate with 92.6 percent although this student later dropped out. A strong first semester does not rule out later difficulties.
If the site fails, open Week4/Alibek/demo_backup.html. Explicitly identify it as saved outputs for four examples; it does not infer on new inputs. Do not substitute a screenshot for an interactive live app while the site is working.

## Slide 10

Aknur — 30 seconds.
The confusion matrix shows the main weakness: only 36 of 159 Enrolled cases are classified correctly. Fifty-three are predicted Dropout and seventy Graduate. The failure we just saw, record 2117, passed all eight first-semester units but later dropped out. We cannot infer the reason for that later outcome. No cohort or withdrawal dates are supplied, so a future evaluation should use time-stamped data and a later-cohort holdout, with course-level audits.

## Slide 11

Alibek — 30 seconds.
Our answer is that the two ratios do not show a clear, stable improvement for fixed Logistic Regression. Held-out AP increases by 0.0018, but the 95 percent paired-bootstrap interval runs from -0.0015 to 0.0051 and includes zero. Only two of five CV folds improve. First-semester academic evidence is valuable; the incremental benefit of these two ratios is small and uncertain. The app and code links are on this slide. We are ready for questions.

## Slide 12

Not presented. E1–E9 are evidence for the instructor and Q&A.

## Slide 13

Q&A evidence. The Pipeline encapsulates imputation, encoding/scaling, selection and the model. All learned steps fit within each training fold. Forty-three selected columns reach the final XGBoost model. The screenshot shows the executed evidence notebook cell and the actual estimator diagram.

## Slide 14

Q&A evidence. Week 2 training-CV scores accompany each independently tested decision. Encoding and scaling are documented baseline components, not separately measured ablations; do not invent before-and-after numbers for them. Raw numeric correlations did not exceed 0.90; high correlations were found after encoding. Preserve the recorded dataset spelling Nacionality.

## Slide 15

Q&A evidence. MI's rule-selected option is k=all. k=60 is its best reduced alternative, not the final selected method. L1 C=0.1 keeps 43 columns within the pre-set AP tolerance of 0.002 but lowers macro F1. The selector hyperparameter is frozen across Week 3 comparisons, although its fitted support can change by fold and ratio arm.

## Slide 16

Q&A evidence. Each search evaluates 50 candidates × 5 folds = 250 CV fits, not 50 total fits. Reported times are from the executed Week 3 notebook. The XGBoost search explores 126, 252 and 504 rounds after an inner training-only early-stopping demonstration found 252; early stopping is disabled during the subsequent outer CV fits. The holdout does not choose the round count or best candidate.

## Slide 17

Q&A evidence. These are unsuccessful or limiting results, not abandoned values hidden from the report. PCA hurts LR AP, the ratio gain is uncertain, and the L1 selector inherited from LR is not best for XGBoost. The no-selector ablation is descriptive and does not retrospectively replace the preselected deployed configuration.

## Slide 18

Q&A evidence. Roles follow the signed Week 3 forms and Git history. Alibek has both modelling and deployment responsibilities in this three-person team. Any member may answer questions about any part. The table records concrete earlier contributions rather than assigning ownership from commit authorship alone.

## Slide 19

Q&A evidence. Disclose the actual scope of AI assistance: implementation, analysis checks and drafting/assembly. Do not state that AI was used only for conceptual help or debugging, and do not reproduce signatures certifying that statement. Each member should personally review the submitted materials and be able to explain the methods and results.

## Slide 20

Q&A evidence. In[n] denotes the execution count displayed in Team19_Week4_Evidence.ipynb, rather than the physical JSON-cell position. The evidence notebook loads saved results and figures; generate_evidence.py regenerates the fixed-split fits/CV and all figures. Search runtimes are separately recorded in E4. Package versions and hashes are in results.json and model metadata.

## Slide 21

References. Full citations and source URLs are also in Week4/references.json and the technical report. Dataset, modelling methods and SHAP sources are cited using the same numbering.

## Rehearsal and demonstration

- Open the public application before the presentation and wake it if needed.

- Use record 2253 for the main demonstration and 2117 for the failure case.

- Keep Week4/Alibek/demo_backup.html on the presentation computer and test it offline.

- Test the public URL from a different physical device and network before submission.

- Check that the three speakers finish within 8 minutes, including transitions.
