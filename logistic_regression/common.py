"""
common.py  -  shared helpers for the Online Shoppers Purchase-Intention project.

EVERY team member should import from this file so that all models are compared
on exactly the same data split, the same preprocessing and the same metrics.

Protocol (fixed for the whole team):
  * drop exact duplicate rows (done BEFORE splitting, so no row can sit in both train and test)
  * stratified 80/20 train/test split, random_state = 42
  * all tuning is done with 5-fold StratifiedKFold CV on the TRAIN part only
  * primary selection metric = PR-AUC (average precision); the test set is touched only once, at the end
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
import inspect

DATA_PATH = "data/online_shoppers_intention.csv"
TARGET = "Revenue"
RANDOM_STATE = 42
TEST_SIZE = 0.20

# ---- column groups ---------------------------------------------------------
COUNT_COLS = ["Administrative", "Informational", "ProductRelated"]
DURATION_COLS = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration"]
OTHER_NUM = ["BounceRates", "ExitRates", "PageValues", "SpecialDay"]
# nominal codes (1..n) with no numeric meaning -> treated as categories, not numbers
CAT_COLS = ["Month", "VisitorType", "Weekend", "OperatingSystems", "Browser", "Region", "TrafficType"]
ENGINEERED = ["TotalPages", "TotalDuration"]
# heavily right-skewed columns that get a log(1+x) transform
LOG_COLS = COUNT_COLS + DURATION_COLS + ["PageValues"] + ENGINEERED
NUM_COLS = COUNT_COLS + DURATION_COLS + OTHER_NUM + ENGINEERED
RAW_FEATURES = COUNT_COLS + DURATION_COLS + OTHER_NUM + CAT_COLS


def load_data(path=DATA_PATH, drop_duplicates=True):
    df = pd.read_csv(path)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)
    df["Weekend"] = df["Weekend"].astype(bool)
    return df


def get_split(df=None):
    """Stratified train/test split shared by the whole team."""
    if df is None:
        df = load_data()
    X, y = df[RAW_FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


# ---- stateless feature engineering (safe inside a Pipeline: nothing is learned from data) ----
def add_features(X):
    X = X.copy()
    X["TotalPages"] = X[COUNT_COLS].sum(axis=1)
    X["TotalDuration"] = X[DURATION_COLS].sum(axis=1)
    for c in LOG_COLS:
        X[c] = np.log1p(X[c])
    for c in CAT_COLS:
        X[c] = X[c].astype(str)
    return X


def _ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:           # older scikit-learn
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor():
    """Feature engineering + scaling of numerics + one-hot of categoricals.
    Fitted on training folds only when used inside a Pipeline / GridSearchCV."""
    ct = ColumnTransformer(
        [("num", StandardScaler(), NUM_COLS), ("cat", _ohe(), CAT_COLS)],
        verbose_feature_names_out=False,
    )
    return Pipeline([("features", FunctionTransformer(add_features)), ("encode", ct)])


def make_logreg(kind="l2", C=1.0, class_weight=None, max_iter=5000):
    """Logistic regression with an L1 or L2 penalty, working on old and new scikit-learn."""
    params = dict(C=C, class_weight=class_weight, max_iter=max_iter,
                  solver="liblinear", random_state=RANDOM_STATE)
    if inspect.signature(LogisticRegression.__init__).parameters["penalty"].default == "deprecated":
        params["l1_ratio"] = 1.0 if kind == "l1" else 0.0      # scikit-learn >= 1.8
    else:
        params["penalty"] = kind                                  # scikit-learn < 1.8
    return LogisticRegression(**params)


def make_pipeline(kind="l2", C=1.0, class_weight=None):
    return Pipeline([("prep", build_preprocessor()), ("clf", make_logreg(kind, C, class_weight))])


def get_feature_names(model):
    """Names of the columns the classifier actually sees (after encoding)."""
    return list(model.named_steps["prep"].named_steps["encode"].get_feature_names_out())


# ---- evaluation ------------------------------------------------------------
def evaluate(model, X, y, threshold=0.5):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "specificity": float(tn / (tn + fp)),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
