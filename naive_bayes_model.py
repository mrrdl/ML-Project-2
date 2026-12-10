"""
Gaussian Naive Bayes - Online Shoppers Purchase Intention (AIT511 Project II, Problem 3.5)
Standalone script. Usage:
    python naive_bayes_model.py                # full feature set
    python naive_bayes_model.py --no-pagevalues  # ablation without PageValues
Needs: online_shoppers_intention.csv in the same folder.
"""
import sys, warnings, joblib
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, brier_score_loss)
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
warnings.filterwarnings("ignore")

SEED = 42
DROP_PV = "--no-pagevalues" in sys.argv
LOG_COLS = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
            "ProductRelated", "ProductRelated_Duration", "PageValues", "TotalPages", "TotalDuration", "AvgTimePerPage"]
PLAIN_COLS = ["BounceRates", "ExitRates", "SpecialDay", "Weekend"]
CAT_COLS = ["Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType"]
if DROP_PV: LOG_COLS.remove("PageValues")

# ---------------- data ----------------
df = pd.read_csv("online_shoppers_intention.csv").drop_duplicates().reset_index(drop=True)  # 125 duplicates removed before split
df["Weekend"] = df["Weekend"].astype(int)
for c in ["OperatingSystems", "Browser", "Region", "TrafficType"]: df[c] = df[c].astype(str)  # nominal codes
y = df.pop("Revenue").astype(int); X = df
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"train {Xtr.shape}, test {Xte.shape}, purchase rate train {ytr.mean():.3f}")

# ---------------- preprocessing ----------------
def add_features(d):
    d = d.copy()
    d["TotalPages"] = d.Administrative + d.Informational + d.ProductRelated
    d["TotalDuration"] = d.Administrative_Duration + d.Informational_Duration + d.ProductRelated_Duration
    d["AvgTimePerPage"] = (d.TotalDuration / d.TotalPages.replace(0, np.nan)).fillna(0)
    return d

class Dense(BaseEstimator, TransformerMixin):          # GaussianNB needs a dense array
    def fit(self, X, y=None): return self
    def transform(self, X): return X.toarray() if hasattr(X, "toarray") else X

pre = ColumnTransformer([
    ("log", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("sc", StandardScaler())]), LOG_COLS),
    ("num", StandardScaler(), PLAIN_COLS),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)])
pipe = Pipeline([("fe", FunctionTransformer(add_features)), ("pre", pre), ("dense", Dense()), ("clf", GaussianNB())])

# ---------------- model selection: 5-fold stratified CV, primary metric PR-AUC ----------------
grid = {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1, 1]}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
gs = GridSearchCV(pipe, grid, cv=cv, refit="pr_auc", n_jobs=-1,
                  scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1"}).fit(Xtr, ytr)
i = gs.best_index_; r = gs.cv_results_
print("\nBest params:", gs.best_params_)
print(f"CV PR-AUC {r['mean_test_pr_auc'][i]:.3f} +/- {r['std_test_pr_auc'][i]:.3f} | CV ROC-AUC {r['mean_test_roc_auc'][i]:.3f} | CV F1 {r['mean_test_f1'][i]:.3f}")
for p, s in zip(r["params"], r["mean_test_pr_auc"]): print("   ", p, round(s, 3))

# ---------------- final evaluation on untouched test set (done once) ----------------
model = gs.best_estimator_
prob = model.predict_proba(Xte)[:, 1]; pred = (prob >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
print("\nTEST RESULTS (threshold 0.5)")
print(f"Accuracy {accuracy_score(yte, pred):.3f} | Precision {precision_score(yte, pred):.3f} | Recall {recall_score(yte, pred):.3f} | "
      f"F1 {f1_score(yte, pred):.3f}")
print(f"ROC-AUC {roc_auc_score(yte, prob):.3f} | PR-AUC {average_precision_score(yte, prob):.3f} | Brier {brier_score_loss(yte, prob):.3f}")
print(f"Confusion matrix  TN={tn} FP={fp} FN={fn} TP={tp}")
joblib.dump(model, "naive_bayes_pipeline%s.joblib" % ("_noPV" if DROP_PV else ""))
