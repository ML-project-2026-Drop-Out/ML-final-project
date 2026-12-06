import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
NOMINAL = [
    "Marital status", "Application mode", "Course", "Previous qualification", "Nacionality",
    "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation",
]
BINARY = [
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Gender", "Scholarship holder", "International",
]
NUMERIC = [
    "Application order", "Previous qualification (grade)", "Admission grade", "Age at enrollment",
    "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)",
    "Unemployment rate", "Inflation rate", "GDP",
]
RAW_PREDICTORS = NOMINAL + BINARY + NUMERIC
REMOVED_S2 = ["Educational special needs", "Nacionality", "International", "Daytime/evening attendance"]
USED_PREDICTORS = [column for column in RAW_PREDICTORS if column not in REMOVED_S2]
ENROLLED = "Curricular units 1st sem (enrolled)"
APPROVED = "Curricular units 1st sem (approved)"
WITHOUT_EVAL = "Curricular units 1st sem (without evaluations)"
RATIO_FEATURES = ["ratio_approved_1st", "ratio_without_eval_1st"]


class FirstSemesterFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, ratio_approved=False, ratio_without_eval=False):
        self.ratio_approved = ratio_approved
        self.ratio_without_eval = ratio_without_eval

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        enrolled = X[ENROLLED]
        safe = enrolled.clip(lower=1)
        X["zero_enrolled_1st"] = enrolled.eq(0).astype(float).where(enrolled.notna())
        if self.ratio_approved:
            X["ratio_approved_1st"] = X[APPROVED] / safe
        if self.ratio_without_eval:
            X["ratio_without_eval_1st"] = X[WITHOUT_EVAL] / safe
        return X

    def get_feature_names_out(self, input_features=None):
        extra = ["zero_enrolled_1st"] + ["ratio_approved_1st"] * self.ratio_approved
        extra += ["ratio_without_eval_1st"] * self.ratio_without_eval
        return np.asarray(list(self.feature_names_in_) + extra, dtype=object)


def make_pipeline(model, ratios=True):
    numeric = [column for column in NUMERIC if column not in REMOVED_S2]
    if ratios:
        numeric += RATIO_FEATURES
    nominal = [column for column in NOMINAL if column not in REMOVED_S2]
    binary = [column for column in BINARY if column not in REMOVED_S2] + ["zero_enrolled_1st"]
    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(
                handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False,
            )),
        ]), nominal),
        ("bin", SimpleImputer(strategy="most_frequent"), binary),
    ], remainder="drop", verbose_feature_names_out=False)
    return Pipeline([
        ("features", FirstSemesterFeatures(ratio_approved=ratios, ratio_without_eval=ratios)),
        ("preprocess", preprocess),
        ("select", SelectFromModel(LogisticRegression(
            l1_ratio=1.0, solver="saga", C=0.1, max_iter=5000, random_state=RANDOM_STATE,
        ))),
        ("model", model),
    ]).set_output(transform="pandas")
