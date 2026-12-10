"""
Decision Tree - Online Shoppers Purchase Intention (AIT511 Project II, Problem 3.5)
Standalone script. Usage:
    python decision_tree_model.py                  # full feature set
    python decision_tree_model.py --no-pagevalues  # ablation without PageValues
Needs: online_shoppers_intention.csv in the same folder.
"""
import sys, warnings, joblib
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, brier_score_loss)
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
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

pre = ColumnTransformer([
    ("log", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("sc", StandardScaler())]), LOG_COLS),
    ("num", StandardScaler(), PLAIN_COLS),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)])
# (scaling is not needed by trees but keeps the preprocessing identical to the Naive Bayes experiment)
pipe = Pipeline([("fe", FunctionTransformer(add_features)), ("pre", pre), ("clf", DecisionTreeClassifier(random_state=SEED))])

# ---------------- model selection: 5-fold stratified CV, primary metric PR-AUC ----------------
grid = {"clf__max_depth": [3, 5, 7, 10],
        "clf__min_samples_leaf": [5, 20, 50],
        "clf__class_weight": [None, "balanced"]}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
gs = GridSearchCV(pipe, grid, cv=cv, refit="pr_auc", n_jobs=-1,
                  scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1"}).fit(Xtr, ytr)
i = gs.best_index_; r = gs.cv_results_
print("\nBest params:", gs.best_params_)
print(f"CV PR-AUC {r['mean_test_pr_auc'][i]:.3f} +/- {r['std_test_pr_auc'][i]:.3f} | CV ROC-AUC {r['mean_test_roc_auc'][i]:.3f} | CV F1 {r['mean_test_f1'][i]:.3f}")

# ---------------- final evaluation on untouched test set (done once) ----------------
model = gs.best_estimator_; tree = model.named_steps["clf"]
prob = model.predict_proba(Xte)[:, 1]; pred = (prob >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
print("\nTEST RESULTS (threshold 0.5)")
print(f"Accuracy {accuracy_score(yte, pred):.3f} | Precision {precision_score(yte, pred):.3f} | Recall {recall_score(yte, pred):.3f} | "
      f"F1 {f1_score(yte, pred):.3f}")
print(f"ROC-AUC {roc_auc_score(yte, prob):.3f} | PR-AUC {average_precision_score(yte, prob):.3f} | Brier {brier_score_loss(yte, prob):.3f}")
print(f"Confusion matrix  TN={tn} FP={fp} FN={fn} TP={tp}")
print(f"Tree depth {tree.get_depth()}, leaves {tree.get_n_leaves()}")

# ---------------- interpretation ----------------
names = [n.split("__")[1] for n in model.named_steps["pre"].get_feature_names_out()]
imp = pd.Series(tree.feature_importances_, index=names).sort_values(ascending=False)
print("\nTop 10 feature importances:\n", imp.head(10).round(3).to_string())
print("\nTop of the tree (features are standardised):\n", export_text(tree, feature_names=names, max_depth=2))
joblib.dump(model, "decision_tree_pipeline%s.joblib" % ("_noPV" if DROP_PV else ""))
