import html
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
WEEK4 = HERE.parent
RESULTS = json.loads((WEEK4 / 'analysis/results.json').read_text())
REFERENCES = json.loads((WEEK4 / 'references.json').read_text())
DEPLOYMENT = json.loads((WEEK4 / 'deployment.json').read_text())
MODELS = ['Logistic Regression', 'Random Forest', 'Gradient Boosting', 'XGBoost']
ABBREVIATIONS = ['LR', 'RF', 'GB', 'XGB']
PUBLIC_URL = DEPLOYMENT.get('public_url') or 'https://projectmlteam19.streamlit.app/'
REPOSITORY = DEPLOYMENT['repository']


def esc(value):
    return html.escape(str(value))


def metric(model, name):
    return RESULTS['models'][model]['metrics'][name]


def score_cell(value):
    return f"<span class='cv'>{value['cv_mean']:.4f} ± {value['cv_sd']:.4f}</span><span class='test'>{value['test']:.4f}</span>"


def comparison_table(rows):
    header = '<tr><th>Metric</th>' + ''.join(f'<th>{name}<br><small>CV mean ± SD / test</small></th>' for name in ABBREVIATIONS) + '</tr>'
    body = ''.join('<tr><td>' + label + '</td>' + ''.join('<td>' + score_cell(metric(model, key)) + '</td>' for model in MODELS) + '</tr>' for key, label in rows)
    return '<table class="metrics">' + header + body + '</table>'


def table(headers, rows, class_name=''):
    return '<table class="' + class_name + '"><tr>' + ''.join('<th>' + str(x) + '</th>' for x in headers) + '</tr>' + ''.join('<tr>' + ''.join('<td>' + str(x) + '</td>' for x in row) + '</tr>' for row in rows) + '</table>'


def figure(name, caption, height=260):
    return f'<figure><img src="../analysis/figures/{name}.png" style="max-height:{height}px" alt="{esc(caption)}"><figcaption>{caption}</figcaption></figure>'


def page(number, title, body, extra=''):
    return f'<section class="page {extra}" data-page="{number}"><div class="running">TEAM 19 · STUDENT DROPOUT AND THE FIRST-SEMESTER LEARNING PROFILE</div><div class="content">{title}{body}</div><footer><span>Week 4 · Technical report</span><span>{number}</span></footer></section>'


abstract = '''First-semester pass counts do not distinguish a student passing four of four units from one passing four of eight. We test whether two workload-normalised ratios improve Dropout-class average precision (AP) in a fixed multinomial Logistic Regression pipeline on the UCI student-outcome dataset. All 4,424 students and three outcomes are retained. A stratified 80/20 split and five training folds separate evaluation from parameter fitting; three tree ensembles are tuned with 50 random-search candidates each. Logistic Regression gains 0.00175 held-out AP from the ratios, but its paired 95% bootstrap interval is [−0.00147, 0.00513] and its mean paired CV change is −0.00061. The evidence therefore does not establish a reliable ratio benefit. Among the four frozen Week 3 pipelines, XGBoost has the highest CV AP (0.83393 ± 0.01960) and test AP 0.82818. Removing all first-semester academic information lowers its CV AP to 0.63155; removing the L1 selector raises it to 0.83903. SHAP identifies approval progress as a strong predictive signal, while errors concentrate in the Enrolled class. A Streamlit application exposes individual and batch predictions with local explanations, with an offline backup for demonstration.'''

p1 = '''
<div class="title-block"><div class="eyebrow">MSc Machine Learning · Team 19</div><h1>Student Dropout and the<br>First-Semester Learning Profile</h1><p class="subtitle">Controlled feature construction, model comparison and an explainable application</p>
<div class="authors"><b>Baisholanov Alibek</b> · 26MD0632<br><b>Kim Yuriy</b> · 26MD0634<br><b>Seidazym Aknur</b> · 26MD0372</div></div>
<h2>1. Abstract</h2><p class="abstract">''' + abstract + '''</p>
<h2>2. Introduction</h2>
<p>Academic progress after enrolment can help a university identify students who may need support. A useful model must distinguish limited progress from a limited study load and must make predictions from information available at the intended decision point. Our primary question is: <em>on the UCI student-outcome dataset, does adding first-semester approved/enrolled and without-evaluations/enrolled ratios to a fixed multinomial Logistic Regression pipeline improve held-out Dropout-class AP over the same pipeline with raw counts?</em> The supporting questions ask whether the result persists for tree ensembles and how much predictive performance is lost without first-semester academic information.</p>
<p>Realinho et al. [2] describe the institutional dataset and its three outcomes, providing a basis for studying prediction beyond a binary graduation/dropout distinction. Martins et al. [3] compare models at several phases of the first academic year and find their best results after semester one. Delen [4] compares individual and ensemble methods for student retention, illustrating why model choice and the treatment of class imbalance both matter. These studies motivate early academic prediction; our contribution is a narrower controlled comparison of two ratios while the Logistic Regression configuration and validation design remain fixed.</p>
<p>We retain all three outcomes, exclude information with unsuitable or unclear recording times, and report ranking and class-specific metrics. The ratio comparison is paired at both the CV-fold and held-out-student levels. A second contribution is a reproducible application that applies the same fitted transformations and explains the Dropout score, while preserving the distinction between predictive association and a demonstrated cause of withdrawal.</p>
'''

selection_rows = [
 ['No selection', '96', '0.8244 ± 0.0253', '0.6342'],
 ['Mutual information, k = 60', '60', '0.8223 ± 0.0263', '0.6265'],
 ['Mutual information, k = all', '96', '0.8244 ± 0.0253', '0.6342'],
 ['L1 selector, C = 0.1', '43', '0.8224 ± 0.0254', '0.6183'],
]
p2 = '''
<p>The current UCI release [1] contains 4,424 student records, 36 predictors and one target. Our CSV audit finds no missing cells and no duplicated rows. Graduate accounts for 2,209 records (49.93%), Dropout for 1,421 (32.12%) and Enrolled for 794 (17.95%). Outcomes refer to status at the normal end of a degree, rather than a withdrawal event dated at the end of semester one. The label Enrolled therefore represents an unresolved outcome, not a fourth academic grade.</p>
<p>Six second-semester fields are excluded because our intended information horizon ends after semester one. Debtor and Tuition fees up to date are also excluded because their observation times are unclear. These decisions leave 28 raw predictors. Week 2 training-CV checks remove Educational special needs, Nacionality, International and Daytime/evening attendance from the ColumnTransformer, leaving 24 used raw fields. The input frame can retain the four dropped fields, but they do not enter the model.</p>
<p>Numeric and binary training correlations have no pair above |r| = 0.90. After encoding, five pairs exceed that threshold. Nationality and International encode the same distinction after rare-category pooling; attendance is determined by the recorded course for evening students. We remove these redundant fields only after checking their CV effect. We retain the raw first-semester counts because enrolled, approved and credited units have different meanings, despite correlations of 0.768 and 0.772 for the strongest raw pairs.</p>
<div class="formula">approval ratio = approved / max(enrolled, 1)<br>no-evaluation ratio = without evaluations / max(enrolled, 1)</div>
<p>Both arms include a zero-enrolment flag, so that separate signal cannot account for a ratio gain. The 180 zero-enrolment records avoid division by zero through the denominator rule; they do not establish an absence of academic work.</p>
''' + figure('engineering_before_after', 'Figure 1. Raw approved-unit counts and workload-normalised approval ratios in training data. Ratios retain their interpretation despite substantial overlap with the count signal.', 165) + '''
<h3>Feature selection and the frozen representation</h3>
''' + table(['Training-CV configuration', 'Features', 'Dropout AP', 'Macro-F1'], selection_rows) + '''
<p class="caption">Table 1. Week 2 selector comparison. Scores use the same five training folds. The original selection rule accepted a reduction within 0.002 AP of the full representation.</p>
<p>The L1 rule yields 43 of 96 encoded features on the full training split, retaining the approval ratio and dropping the no-evaluation ratio. Lower macro-F1 is a cost of this compact AP-oriented representation. The selector rule is fixed across folds, not a pre-fitted mask. PCA retains 16 components at 90% variance but lowers LR CV AP to 0.7842, so named features are retained.</p>
'''

tuning_rows=[]
for x in RESULTS['tuning']:
    name=x['model']
    params=x['best_params']
    best='; '.join(f'{k}={v}' for k,v in params.items())
    tuning_rows.append([name, f"{x['pre_cv_mean']:.4f} ± {x['pre_cv_sd']:.4f}", f"{x['post_cv_mean']:.4f} ± {x['post_cv_sd']:.4f}", f"{x['tuning_seconds']:.1f}",esc(best)])
p3 = '''
<p>The split is stratified, with 3,539 training and 885 test students, using random_state = 42. The test set contains 284 Dropout, 159 Enrolled and 442 Graduate records. All models use StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on the training split. Feature construction, imputation, encoding, scaling and selection are refitted within each training fold; no fitted imputer, category encoder or selector is transferred from a validation fold.</p>
<div class="pipeline"><span>First-semester<br>feature construction</span><b>→</b><span>ColumnTransformer<br>imputation + encoding/scaling</span><b>→</b><span>L1 feature<br>selection</span><b>→</b><span>Classifier</span></div>
<p>Numeric variables use median imputation and StandardScaler. Nominal codes use mode imputation and one-hot encoding with min_frequency = 0.01 and handle_unknown = infrequent_if_exist; the codes are not treated as ordered measurements. Binary fields use mode imputation. Imputers are retained even though the source has no missing values because the deployed input may contain blanks. SelectFromModel uses an L1 Logistic Regression estimator with C = 0.1, saga optimisation, max_iter = 5000 and seed 42. The final LR classifier has default model parameters, with max_iter raised to 2000 for convergence.</p>
<h3>Model comparison and parameter search</h3>
<p>Logistic Regression is the fixed baseline. Random Forest and Gradient Boosting provide intermediate nonlinear comparisons; XGBoost [5] is the advanced model. Each ensemble uses RandomizedSearchCV with 50 candidates and five folds, giving 250 candidate fits per search. Only model parameters are searched. Refitting uses Dropout AP, not accuracy or the held-out score. Selected configurations use the shared multi-metric evaluation helper.</p>
''' + table(['Model', 'Default CV AP', 'Tuned CV AP', 'Search s', 'Selected parameters'], tuning_rows, 'tuning') + '''
<p class="caption">Table 2. Actual Week 3 search outputs; times describe those runs and depend on hardware. Search spaces and all 50-candidate settings are preserved in the executed modelling notebook.</p>
<p>The Random Forest search varies tree count, depth, leaf size, feature subsampling and class weights. Gradient Boosting varies tree count, learning rate, depth, subsampling and leaf size. XGBoost additionally varies column subsampling, minimum child weight and L2 regularisation. A separate inner 80/20 stratified training/validation split demonstrates early stopping: best validation log loss is 0.6385 at 252 boosting rounds, and training stops at 302 rounds. Counts of 126, 252 and 504 trees are then searched with early stopping disabled inside CV, avoiding use of the outer validation labels as an early-stopping set.</p>
<h3>Metrics and uncertainty</h3>
<p>The primary statistic is Dropout-vs-rest average precision, AP = Σ (R<sub>n</sub> − R<sub>n−1</sub>)P<sub>n</sub>, computed from predicted probabilities. Tables label this explicitly as AP; it is not trapezoidal integration of a precision–recall curve. Macro AP and one-vs-rest macro ROC-AUC average across the three classes. Precision, recall, F1, accuracy and multiclass MCC use the maximum-probability class. CV summaries report the mean and sample standard deviation over five folds; this SD is not a confidence interval. Section 5 describes the paired test bootstrap used for the research question.</p>
'''

aggregate_rows=[('dropout_ap','Dropout AP'),('macro_ap','AP, macro'),('roc_auc_ovr','ROC-AUC, OvR macro'),('accuracy','Accuracy'),('precision_macro','Precision, macro'),('recall_macro','Recall, macro'),('f1_macro','F1, macro'),('mcc','Multiclass MCC')]
per_class_rows=[(prefix+'_'+cls,label+' · '+cls.capitalize()) for cls in ['dropout','enrolled','graduate'] for prefix,label in [('precision','Precision'),('recall','Recall'),('f1','F1')]]
p4 = '''
<p>Table 3 compares four frozen pipelines on the same folds and test students. LR, RF, GB and XGB denote Logistic Regression, Random Forest, Gradient Boosting and XGBoost. Each cell shows <em>CV mean ± sample SD</em> above the <b>test score</b>.</p>
''' + comparison_table(aggregate_rows) + '''
<p class="caption">Table 3a. Aggregate and ranking metrics. XGBoost leads the four fixed pipelines on the prespecified CV Dropout AP criterion (0.8339), exceeding LR by 0.0115. This comparison does not show that it wins on every metric or configuration.</p>
''' + comparison_table(per_class_rows) + '''
<p class="caption">Table 3b. Class-specific precision, recall and F1. True test supports are Dropout 284, Enrolled 159 and Graduate 442. Enrolled performance remains visible despite the majority Graduate class.</p>
<p>LR has higher test AP (0.8325 versus 0.8282), macro-F1 and MCC than XGBoost. We retain the training-CV choice instead of switching after inspecting the test ranking. The 0.0007 XGBoost–GB CV gap is small relative to fold variation and does not establish a population advantage.</p>
'''

ranking_rows=[(prefix+'_'+cls,label+' · '+cls.capitalize()) for cls in ['dropout','enrolled','graduate'] for prefix,label in [('roc_auc','ROC-AUC, OvR'),('ap','AP')]]
ratio_rows=[]
bootstrap_rows=[]
for name,comparison in RESULTS['ratio_comparisons'].items():
 for arm in ['raw','ratios']:
  a=comparison[arm]
  ap=a['metrics']['dropout_ap']
  ratio_rows.append([name, 'Raw counts' if arm=='raw' else 'Raw + ratios',a['selected_features'],f"{ap['cv_mean']:.4f} ± {ap['cv_sd']:.4f}",f"{ap['test']:.4f}"])
 b=comparison['test_bootstrap']
 bootstrap_rows.append([name,f"{comparison['cv_paired_delta_mean']:+.5f} ± {comparison['cv_paired_delta_sd']:.5f}",f"{b['delta_ap']:+.5f}",f"[{b['ci_lower']:+.5f}, {b['ci_upper']:+.5f}]"])
p5='''
<h3>Class-specific ranking performance</h3>
''' + comparison_table(ranking_rows) + '''
<p class="caption">Table 3c. Per-class one-vs-rest ROC-AUC and AP complete the comparison. Dropout AP is repeated here for consistency with the class-wise format. Together Tables 3a–c report all evaluation metrics, rather than only the selected model's scores.</p>
<h3>Answering the controlled ratio question</h3>
<p>The raw and ratio arms use the same split, folds, classifier settings, zero-enrolment flag and selector rule. Each arm refits its own preprocessing and selection within training data. Therefore the intervention is the availability of the two engineered ratios, not a change in the classifier or an additional zero-enrolment signal.</p>
''' + table(['Model', 'Input arm', 'Selected', 'CV Dropout AP', 'Test AP'],ratio_rows) + '''
<p class="caption">Table 4. Paired input-arm comparison; XGBoost keeps its Week 3 tuned parameters in both arms.</p>
''' + table(['Model', 'Paired CV ΔAP', 'Test ΔAP', 'Paired test 95% interval'],bootstrap_rows) + '''
<p class="caption">Table 5. Differences are ratios minus raw counts. Test intervals use 1,000 paired student-level percentile bootstrap resamples, seed 42. Both arms use the same resampled test indices.</p>
<p>For LR, the primary comparison, test AP rises by 0.00175, but the 95% interval crosses zero. The CV change is −0.00061 and only two of five folds improve. XGBoost shows a larger positive test difference of 0.00772, but its interval also crosses zero and only three folds improve. We therefore find no reliable incremental ratio benefit on this split. The intervals quantify held-out sampling variation conditional on the fitted models; they do not include uncertainty from training, feature-selection choices or hyperparameter search.</p>
<p>The small changes are consistent with the input distribution: 80.6% of training students enrol in five to seven first-semester units, and the training correlation between approved count and approval ratio is 0.81. Raw counts already capture much of the ranking information. The proposal question is therefore retained even though the ratio gain is inconclusive.</p>
'''

ablation_rows=[]
for name,a in RESULTS['ablations'].items():
 ap=a['metrics']['dropout_ap']
 ablation_rows.append([name,a['selected_features'],f"{ap['cv_mean']:.4f} ± {ap['cv_sd']:.4f}",f"{a['delta_cv_ap_vs_full']:+.4f}",f"{ap['test']:.4f}",f"{a['metrics']['f1_macro']['test']:.4f}",f"{a['metrics']['mcc']['test']:.4f}"])
p6='''
<p>The full reference is the frozen 43-feature Week 3 XGBoost pipeline. Each experiment removes one distinct component while retaining the same split, folds and remaining tuned model settings. Removing first-semester academics is one grouped information component: all six academic fields and their derived ratios and zero-enrolment flag are excluded together. This avoids leaving a derived proxy behind after removing its source columns. No experiment uses test scores to retune the model.</p>
''' + table(['Configuration','Features','CV Dropout AP','ΔCV AP','Test AP','Test macro-F1','Test MCC'],ablation_rows,'ablation') + '''
<p class="caption">Table 6. Component-wise ablation. Features are counted after preprocessing/selection on the complete training split and can differ in individual CV folds. Deltas use the full reference, not the row above.</p>
''' + figure('ablation_comparison','Figure 2. Training-CV Dropout AP for the full pipeline and component removals. Error bars are fold SD, not uncertainty intervals for pairwise differences.',255) + '''
<p>First-semester academic information is the dominant component. Its removal lowers CV AP from 0.8339 to 0.6316 (Δ −0.2024) and test AP from 0.8282 to 0.6341. This result answers the second supporting question: admission, background and macroeconomic fields alone retain some signal, but cannot replace observed semester-one progress. Default XGBoost settings also lower CV AP by 0.0306, showing that the tuning stage contributes more than the two ratios in this representation.</p>
<p>Removing the two ratios lowers CV AP by only 0.0015. Removing L1 selection instead <em>raises</em> CV AP to 0.8390 (Δ +0.0051), the highest value among these ablation configurations, and increases test macro-F1 to 0.6281 while slightly reducing test AP. The selector therefore cannot be described as a predictive improvement for this tree model. Its original justification was the Week 2 compactness/AP trade-off, not a guarantee of benefit for every later classifier.</p>
<p>We keep the already frozen Week 3 pipeline in the deployment so the application, explanations and four-model comparison refer to the same fitted configuration. We report the stronger no-selector CV result openly and treat selector choice as a model-dependent decision to revisit in a new, nested validation study. This preserves comparability without mislabelling the deployed model as the best of every variant examined.</p>
'''

shap_top=RESULTS['shap']['global'][:5]
importance_rows=[[x['label'],f"{x['mean_abs_shap']:.4f}"] for x in shap_top]
p7='''
<p>TreeExplainer [6] is applied to the fitted XGBoost estimator after the training-fitted feature, preprocessing and selector steps. The explanations therefore refer to the model's 43 named transformed features. We analyse the Dropout class across the 885 held-out records. The default tree-path-dependent formulation uses the model's training path statistics; no held-out outcomes are used to construct the explainer.</p>
''' + figure('shap_global','Figure 3. Global SHAP summary for the selected XGBoost Dropout raw margin on the held-out set. Each point is one student’s feature attribution; colour encodes that transformed feature value. Positive effects increase the Dropout margin.',420) + '''
''' + '''
<p>The approval ratio has the largest mean absolute attribution (0.6376), followed by age at enrolment (0.2691), approved units (0.1510), first-semester grade (0.1381) and unemployment rate (0.1316). Low approval progress and low grades generally push the Dropout margin upward. Older entrants receive higher Dropout-margin contributions in many records, but the figure does not establish that age causes dropout or that treating age differently would improve an outcome.</p>
<p>The prominence of the approval ratio does not contradict the inconclusive raw-versus-ratio experiment. A fitted tree can assign substantial credit to a convenient ratio while a different tree fitted without it reconstructs similar ranking information from its correlated counts. Feature attribution describes how this fitted model uses its representation; the paired arm comparison measures whether making that representation available adds predictive value.</p>
<p>SHAP additivity is checked against the model's raw Dropout margin. In multiclass XGBoost, the probability is a softmax of all three class margins. Adding or subtracting a SHAP value is therefore not a change of the same size in Dropout probability, and an individual Dropout-margin explanation alone does not account for every aspect of the final class decision.</p>
'''

correct,error=RESULTS['shap']['local']
p8='''
<h3>Local explanations: a correct prediction and a confident failure</h3>
<p>The examples are chosen deterministically: the most confidently correct held-out Dropout and a true Dropout most confidently classified as Graduate. These illustrative extremes do not represent typical confidence.</p>
''' + figure('shap_local_correct','Figure 4. Correct Dropout prediction, dataset index 2253. Input values are shown in their original numeric units or as named category indicators; the effects remain on the raw-margin scale.',265) + '''
<p>Record 2253 passes 0 of 5 enrolled units, has a semester grade of 0, admission grade 95.1 and age 49. The predicted Dropout probability is 99.74%. The approval-ratio effect is +1.076, the unknown maternal-qualification indicator contributes +0.625, admission grade +0.517 and age +0.403. Together with the other effects, they move the Dropout margin from a base value of 0.018 to 3.661. The strongest academic evidence is limited progress relative to the recorded workload, rather than one background characteristic alone.</p>
''' + figure('shap_local_error','Figure 5. Misclassified Dropout, dataset index 2117. The model predicts Graduate with 92.60% probability despite the recorded final outcome being Dropout.',265) + '''
<p>Record 2117 passes all 8 enrolled units, earns 12.83 and is aged 18 at enrolment. The approval ratio (−0.626), age (−0.183), approved count (−0.180) and grade (−0.171) lower the Dropout margin to −1.485; Dropout probability is 3.31%. The observed academic profile resembles successful students, yet the recorded final outcome differs. Later changes, transfer or unrecorded personal circumstances could explain such a case, but the dataset does not identify its cause. A confident prediction is therefore not evidence that the eventual outcome is known.</p>
'''

course_names={171:'Animation and Multimedia Design',9853:'Basic Education',9130:'Equinculture',9991:'Management, evening',9500:'Nursing',8014:'Social Service, evening'}
course_rows=[]
for code in [171,9853,9130,9991,9500,8014]:
 x=next(v for v in RESULTS['errors']['courses'] if v['course']==code)
 course_rows.append([f"{code} · {course_names[code]}",x['n'],x['errors'],f"{x['error_rate']:.1%}"])
group_rows=[[x['group'],x['n'],x['errors'],f"{x['accuracy']:.1%}"] for x in RESULTS['errors']['groups'] if x['group'] in ['Zero first-semester enrolments','Positive first-semester enrolments','Age under 25','Age 25 or older','Gender code 0','Gender code 1']]
p9='''
<p>The selected XGBoost predicts 638 of 885 test records correctly, giving 72.09% accuracy. The main error is not a uniform failure across all outcomes: only 36 of 159 Enrolled students are correctly identified. Of the remaining Enrolled students, 53 are predicted as Dropout and 70 as Graduate. Their intermediate academic profiles overlap with both terminal outcomes, making accuracy alone an incomplete description.</p>
''' + figure('confusion_matrix','Figure 6. Held-out XGBoost confusion matrix. The count panel gives the number of students; row normalisation compares error rates across unequal class supports. Rows are recorded outcomes and columns are predictions.',245) + '''
<div class="two-col"><div>''' + table(['Course','Test n','Errors','Error rate'],course_rows,'compact') + '''<p class="caption">Table 7a. Selected course-level error patterns, with denominators. All 17 course counts are retained in the evidence notebook.</p></div><div>''' + table(['Group','Test n','Errors','Accuracy'],group_rows,'compact') + '''<p class="caption">Table 7b. Descriptive subgroup performance. Codes 0 and 1 denote the recorded Gender field, not an inferred identity.</p></div></div>
<p>Course 171 has 20 errors among 40 test students, including 32 zero-enrolment records. That zero-enrolment subgroup has only 50.0% accuracy, compared with 72.9% among the 853 other students. In the training data, the zero-enrolment pattern is strongly linked to Course 171. Its mixed outcomes make it unsafe to read a zero count as a general disengagement signal. The error rate also differs across courses: 47.1% in Basic Education versus 16.4% in Nursing in this split.</p>
<p>The age and gender summaries show variation, but these broad slices differ in course and class composition. Their small or uneven denominators and the absence of a prespecified fairness analysis prevent a causal or fairness conclusion. Course 33 has only two test records and both are errors; that 100% rate is not a stable course ranking. We retain counts beside rates and avoid selecting policy thresholds from these post-hoc slices.</p>
<p>The confident failure in Figure 5 is substantively different from the zero-record cases: strong semester-one performance does not guarantee the final outcome. Together these failures suggest two priorities: separate structural recording patterns from academic progress, and add later, dated information to study outcomes that change after a successful first semester.</p>
'''

verified=DEPLOYMENT.get('anonymous_access_verified',False)
public_status='The public URL was checked in a fresh browser context without a login.' if verified else 'The public deployment URL is recorded below; anonymous-access verification is tracked in the deployment manifest.'
network_status='A separate-device and separate-network check has been recorded in the deployment manifest.' if DEPLOYMENT.get('different_device_and_network_verified') else 'A separate-device and separate-network check remains a team verification step before presentation; a mobile-sized browser viewport alone is not evidence of that check.'
screenshot=HERE/'assets/live_app.png'
ui = '<figure><img src="assets/live_app.png" style="max-height:240px" alt="Public Streamlit application"><figcaption>Figure 7. Student outcome explorer: first-semester inputs, class probabilities and the explanation workflow.</figcaption></figure>' if screenshot.exists() else '<div class="app-flow"><b>Single student</b> → choose or edit a profile → Predict outcome → three class probabilities → Dropout SHAP waterfall<br><b>Batch CSV</b> → upload → validate → predict → download results → select a row for its explanation</div>'
p10=f'''
<p>The application, <em>Student outcome explorer</em>, is deployed with Streamlit Community Cloud [7]. The entrypoint is <code>Week4/Alibek/app.py</code> on the repository's main branch. It loads a saved joblib Pipeline rather than retraining at startup, so browser interactions use the same fitted transformations and XGBoost model evaluated in Sections 5–8.</p>
<div class="url"><b>Public application</b><br><a href="{esc(PUBLIC_URL)}">{esc(PUBLIC_URL)}</a></div>
{ui}
<p>In <em>Single student</em>, users start from a held-out example or a custom profile. Inputs are grouped into first-semester progress, admission, background and economic context. Nominal codes have human-readable category labels. The form accepts the 24 raw fields actually used by preprocessing; excluded timing fields never enter a prediction. After submission, the interface displays Dropout, Enrolled and Graduate probabilities and the maximum-probability class. A full-width waterfall explains the Dropout raw margin. A recorded outcome is shown only when an example has not been changed.</p>
<p><em>Batch CSV</em> supports comma-, semicolon- or tab-separated UTF-8 data, with a downloadable sample and limits of 1,000 rows and 5 MB. It checks required and duplicate columns, numeric validity and relevant input constraints, such as approved units not exceeding enrolled units. Blank feature cells use the training-fitted imputers. Student identifiers are read as text to preserve leading zeros, and the prediction output can be downloaded and re-uploaded without duplicating result columns. A chosen row receives the same local explanation as an individual prediction.</p>
<p>The artifact-aware cache reloads changed models. A fresh-process reload reproduces predictions with maximum absolute probability difference 0.0. Nine inference and four Streamlit interaction tests pass. Automated desktop and mobile-sized Chrome checks exercise anonymous prediction, SHAP rendering, CSV upload and download without app-level JavaScript errors. Hosting-page analytics or browser-policy warnings are separate from the application checks. {public_status} {network_status}</p>
<p>The separately tested <code>Week4/Alibek/demo_backup.html</code> contains four saved real model outputs and their SHAP images. It opens without a network connection and switches examples without external requests. It is explicitly a fixed-example backup: it does not calculate predictions for arbitrary new data. The live demonstration uses the public app first, with record 2253 for a correct prediction and 2117 to explain a failure. The interface presents the output as research evidence, not a basis for automatic penalties or an assertion that an intervention would prevent withdrawal.</p>
'''

p11='''
<p>The primary question has an inconclusive answer in the direction of a very small improvement, rather than evidence of a useful gain. Adding the two first-semester ratios raises LR held-out AP by 0.00175, but the paired 95% interval includes zero and training-CV changes are slightly negative. The XGBoost comparison is also inconclusive under the paired test interval. Both classifiers already receive raw enrolled, approved and unevaluated counts, and most students have similar first-semester loads. In this setting, the ratios offer an intelligible representation more clearly than a proven improvement in ranking.</p>
<p>The strongest positive result concerns the broader academic information component. Removing all first-semester academic fields and their descendants reduces XGBoost CV AP by 0.2024. That difference is substantially larger than the ratio changes and supports the practical value of observing academic progress. It does not establish that the first semester is universally the best warning time: the study deliberately fixes that information horizon and lacks individual withdrawal dates. A student could already have left before the recorded semester summary, and future students may differ from this sample.</p>
<h3>What the validation design can and cannot establish</h3>
<p>The stratified held-out split and fold-specific preprocessing reduce leakage from fitted transformations. They do not remove all selection uncertainty. Week 2 feature-engineering and selector decisions and Week 3 hyperparameters reuse the training folds; the CV design is not nested. The CV winner is therefore a configuration selected on these folds, not an unbiased estimate of the performance of the entire selection process. Moreover, the held-out set has been inspected in Week 3 and again for the predefined Week 4 comparisons. Later component ablations and error slices are exploratory checks on this same split, not a new external test.</p>
<p>The five fold scores overlap in their training students, so their SD is descriptive and does not form a significance test between models. The paired test bootstrap keeps the trained models fixed. Its intervals do not include the variability of a fresh training sample or a repeated parameter search. The small XGBoost-versus-GB CV gap and the reversal of LR and XGBoost on test AP both caution against a categorical claim that one algorithm is superior for the underlying population.</p>
<p>The selector ablation further qualifies the final model claim. L1 selection was chosen for compactness with LR, but no selection gives higher XGBoost CV AP in Week 4. We preserve the frozen application for reproducibility, while treating the new result as evidence that preprocessing decisions should be validated jointly with the classifier. The 43-feature pipeline is the deployed reference, not a claim that 43 features are optimal for tree boosting.</p>
<h3>Limitations of the data and explanations</h3>
<p>The released CSV contains no usable per-student cohort dates, withdrawal timing, reasons for departure or measured response to student support. A random split can therefore mix cohorts and course-specific recording conventions. The strong relationship between Course 171 and zero enrolments shows how an apparent behavioural feature can partly describe data collection. Enrolled is both smaller and less separable than the other classes; its low recall means the tool cannot be presented as an equally reliable three-way decision system. Predicted probabilities have not been calibrated or evaluated for a specific advising capacity, and subgroup summaries do not establish equitable performance.</p>
<p>SHAP attributes a fitted model's score within its chosen representation. Correlated counts and ratios can share or exchange attribution; a high ratio attribution does not imply an incremental ratio advantage or a causal benefit of raising that ratio. The successful and failed examples make this distinction operational: a low-progress profile can be correctly identified, while a strong-progress student can still eventually drop out for reasons absent from the input.</p>
<h3>A concrete next study</h3>
<p>With dated records, the next study would train on earlier cohorts and evaluate once on a later cohort, using a documented end-of-semester-one cutoff and confirmed later outcomes. Within the earlier cohorts, nested CV would jointly compare the selector and no-selector representations, preserve the paired ratio intervention, and assess class-wise calibration. An advising threshold would then be chosen against a stated review capacity and reviewed by course, with support decisions and student outcomes assessed prospectively. This would test advising value prospectively rather than equating retrospective AP with prevented dropout.</p>
'''

reference_html=''.join(f'<p class="reference"><b>[{r["id"]}]</b> {esc(r["authors"])} ({r["year"]}). {esc(r["title"])}. <i>{esc(r["publication"])}</i>. <a href="{esc(r["url"])}">{esc(r.get("doi") or r["url"])}</a>.</p>' for r in REFERENCES)
versions=RESULTS['provenance']['versions']
repro_rows=[['Evidence notebook','Week4/analysis/Team19_Week4_Evidence.ipynb'],['Analysis script','Week4/analysis/generate_evidence.py'],['Fitted application','Week4/Alibek/artifacts/pipeline.joblib'],['Full-precision outputs','Week4/analysis/results.json'],['Prediction-level audit','Week4/analysis/heldout_predictions.csv']]
p12=reference_html+f'''
<h2 class="appendix">Appendix A. Reproducibility and evidence</h2>
<p>Repository: <a href="{esc(REPOSITORY)}">{esc(REPOSITORY)}</a>. The report tables and figures are generated from the executed evidence notebook and the stored full-precision results, rather than copied from rounded screenshots. The model comparison, per-class metrics, tuning, paired bootstrap, ablation, SHAP and error patterns are recorded in evidence cells 5–14 respectively.</p>
''' + table(['Artifact','Repository path'],repro_rows,'paths') + f'''
<p>Environment: Python {versions['python']}, scikit-learn {versions['scikit-learn']}, XGBoost {versions['xgboost']}, SHAP {versions['shap']}, NumPy {versions['numpy']} and pandas {versions['pandas']}. Split, CV and bootstrap seed: 42. The exported application and analysis predictions have exact probability parity for the recorded environment. Input hashes and full fitted settings are stored in the results and artifact metadata.</p>
<p>The original project proposal is <code>Week1/Team19_Week1_Proposal.pdf</code>. The feature-selection and PCA decisions are in <code>Week2/Team19_Week2_FeatureEngineering.ipynb</code>, especially cells 62, 67, 75 and 77 (one-based file-cell positions). The 50-candidate searches and early-stopping demonstration are in <code>Week3/Team19_Week3_Modelling.ipynb</code>. Re-running the evidence script refits the frozen selected configurations; it does not repeat the historical random searches or reinterpret their recorded runtimes as new measurements.</p>
<p>Run the inference and Streamlit checks with <code>python -m unittest discover -s Week4/Alibek/tests -p 'test_*.py' -v</code>. Rebuild this PDF from <code>Week4/report/build_report.py</code> and <code>Week4/report/render_report.cjs</code>. Public deployment and separate-device/network checks are tracked in <code>Week4/deployment.json</code>; an unchecked item must be completed rather than inferred from a local browser test.</p>
'''

pages=[page(1,'',p1),page(2,'<h2>3. Data and Feature Engineering</h2>',p2),page(3,'<h2>4. Methodology</h2>',p3),page(4,'<h2>5. Results</h2>',p4,'dense'),page(5,'<div class="continued">Section 5 · Results, continued</div>',p5,'dense'),page(6,'<h2>6. Ablation Study</h2>',p6),page(7,'<h2>7. Model Interpretability</h2>',p7),page(8,'<div class="continued">Section 7 · Model Interpretability, continued</div>',p8),page(9,'<h2>8. Error Analysis</h2>',p9),page(10,'<h2>9. Deployment</h2>',p10),page(11,'<h2>10. Discussion, Limitations &amp; Future Work</h2>',p11,'discussion'),page(12,'<h2>References</h2>',p12,'references')]
css='''
@page { size: A4; margin: 15mm 17mm 18mm; }
* { box-sizing: border-box; }
html { background: #e8ebed; }
body { margin: 0; color: #17212b; font-family: Georgia, 'Times New Roman', serif; font-size: 10.1pt; line-height: 1.32; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.page { width: 176mm; height: 264mm; margin: 0 auto; position: relative; background: white; break-after: page; padding-bottom: 10mm; }
.page:last-child { break-after: auto; }
.running { border-bottom: 1px solid #b6c1c9; padding: 0 0 7px; margin: 0 0 10px; color: #536879; font: 7.1pt Arial, sans-serif; letter-spacing: .65px; }
.content { display: flow-root; }
footer { position: absolute; width: 100%; bottom: 0; border-top: 1px solid #b6c1c9; padding-top: 7px; display: flex; justify-content: space-between; font: 7.5pt Arial,sans-serif; color:#536879; }
h1,h2,h3,.eyebrow,.subtitle,.authors { font-family: Arial,sans-serif; }
h1 { font-size: 24pt; line-height: 1.1; color:#163f56; margin: 7px 0 9px; letter-spacing:-.5px; }
h2 { font-size: 15.4pt; line-height:1.15; color:#163f56; margin: 0 0 10px; }
h3 { font-size:11pt; color:#163f56; margin:14px 0 6px; }
p { margin: 0 0 8px; text-align: justify; orphans: 2; widows: 2; }
.title-block { margin-bottom: 18px; }
.eyebrow { font-size:8.5pt; text-transform:uppercase; letter-spacing:1px; color:#647987; }
.subtitle { font-size:10.2pt; color:#455e70; margin:0 0 12px; text-align:left; }
.authors { font-size:8.7pt; color:#3e4b54; line-height:1.5; }
.abstract { font-size:9.7pt; }
.title-block + h2 { margin-top:8px; }
.abstract + h2 { margin-top:16px; }
a { color:#1c607f; text-decoration:none; overflow-wrap:anywhere; }
code { font-family:'Courier New',monospace; font-size:.89em; overflow-wrap:anywhere; }
.formula,.app-flow { padding:10px 14px; margin:10px 0; background:#edf3f6; border-left:3px solid #1c607f; font-size:10pt; text-align:center; }
.pipeline { display:flex; align-items:center; gap:7px; justify-content:space-between; padding:10px; margin:8px 0; background:#edf3f6; font:8.5pt/1.3 Arial,sans-serif; text-align:center; }
.pipeline span { flex:1; }
table { width:100%; border-collapse:collapse; margin:9px 0 6px; font:8.5pt/1.25 Arial,sans-serif; table-layout:fixed; }
th { background:#e9f0f4; color:#163f56; font-weight:600; text-align:left; }
th,td { padding:5px 7px; vertical-align:top; border-bottom:1px solid #d1dce2; overflow-wrap:anywhere; }
tr:nth-child(even) td { background:#f8fafb; }
.metrics { font-size:8.1pt; margin:9px 0 7px; }
.metrics th { padding:6px 5px; }
.metrics td { padding:3px 5px; text-align:center; }
.metrics td:first-child,.metrics th:first-child { width:25%; text-align:left; }
.metrics th small { font-size:6.9pt; font-weight:normal; }
.cv { white-space:nowrap; display:block; color:#455e70; }
.test { display:block; font-weight:bold; margin-top:2px; color:#132b3a; }
.tuning { font-size:7.9pt; }
.tuning th:first-child { width:15%; }
.tuning th:nth-child(2),.tuning th:nth-child(3) { width:18%; }
.tuning th:nth-child(4) { width:9%; }
.tuning th:last-child { width:40%; }
.tuning td { padding:7px 5px; }
.ablation { font-size:8.1pt; }
.ablation th:first-child { width:26%; }
.ablation th:nth-child(3) { width:21%; }
.ablation th:nth-child(2) { width:9%; }
.ablation td { padding:7px 5px; }
figure { margin:7px 0 7px; text-align:center; }
figure img { width:100%; object-fit:contain; display:block; }
figcaption,.caption { font:8pt/1.3 Arial,sans-serif; color:#526675; text-align:left; margin:6px 0 9px; }
.continued { font:8.3pt Arial,sans-serif; color:#526675; letter-spacing:.2px; margin:0 0 13px; }
.two-col { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
.compact { font-size:7.8pt; }
.compact th:first-child { width:49%; }
.compact td,.compact th { padding:5px 5px; }
.small-table { width:75%; margin:9px auto 6px; }
.small-table th:first-child { width:70%; }
.url { border:1px solid #b4c9d5; background:#f0f6f9; padding:10px 13px; margin:11px 0; font:10.4pt/1.4 Arial,sans-serif; }
.discussion { font-size:9.8pt; line-height:1.27; }
.discussion p { margin-bottom:8px; }
.discussion h3 { margin-top:10px; }
.references { font-size:9.2pt; line-height:1.3; }
.reference { padding-left:23px; text-indent:-23px; margin-bottom:10px; text-align:left; }
.appendix { margin-top:22px; font-size:13pt; }
.paths { font-size:7.8pt; }
.paths th:first-child { width:28%; }
@media screen { .page { margin:25px auto; padding:0 0 10mm; box-shadow:0 1px 8px #99a6ae; } }
'''
output='<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Team 19 — Week 4 Technical Report</title><style>'+css+'</style></head><body>'+''.join(pages)+'</body></html>'
(HERE/'Team19_Week4_TechnicalReport.html').write_text(output)
print(f'Generated {len(pages)} pages; abstract words: {len(abstract.split())}')
