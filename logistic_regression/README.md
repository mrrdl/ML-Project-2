# Online Shoppers Purchase Intention — Logistic Regression (L1 / L2)
AIT511 Machine Learning · Course Project II · Problem 3.5 (Online Shopping Purchase Intention Prediction)

This folder is the **Logistic Regression (L1 and L2)** part of the team project: notebook, shared helper module, saved models, results and the Streamlit app.

## Dataset
* **Name:** Online Shoppers Purchasing Intention Dataset (Sakar et al.)
* **Source:** https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
* **File used:** `online_shoppers_intention.csv` — 12,330 rows × 18 columns (17 features + target `Revenue`); 12,205 rows after removing 125 duplicates
* **Access date:** _<fill in the date you downloaded it>_
* The data file is **not** included. Unzip the downloaded zip and put the CSV into `data/` (see `data/README.txt`).

## Folder structure
```
├── LogReg_L1_L2_Online_Shoppers.ipynb   # full workflow: EDA → preprocessing → L1/L2 tuning → evaluation → saving
├── common.py                            # shared split / preprocessing / metrics (use the same file for all algorithms)
├── app.py                               # Streamlit application
├── requirements.txt
├── data/                                # put online_shoppers_intention.csv here
├── models/                              # logreg_l1.joblib, logreg_l2.joblib, logreg_final.joblib, logreg_metadata.json
├── results/                             # CSV tables used in the report (CV grid, test metrics, coefficients, ablation, PCA, K-Means)
└── figures/                             # PNG plots used in the report and in the app
```

## How to run
```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 1) (optional) re-run the experiments and regenerate models / tables / figures (~2–3 min)
jupyter notebook LogReg_L1_L2_Online_Shoppers.ipynb       # Run → Restart kernel and run all

# 2) start the web app
streamlit run app.py                                      # opens http://localhost:8501
```
The saved models are already included, so step 2 works without step 1.
If `pip install` complains about the scikit-learn version (older Python), install any recent scikit-learn and **re-run the notebook once** — it regenerates models that match your installation.

## Reproducibility protocol (identical for every team member)
* duplicates removed → stratified 80/20 split, `random_state=42` (`common.get_split()`)
* tuning only with 5-fold `StratifiedKFold` on the training part; test set used once at the end
* primary metric: PR-AUC (average precision), plus ROC-AUC, F1, precision, recall, specificity, confusion matrix (`common.evaluate()`)
* preprocessing (`common.build_preprocessor()`) sits inside a Pipeline, so it is fitted on training folds only

## Key results (details in the notebook / `results/`)
| Model | Best config (5-fold CV) | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test recall / precision (tuned threshold) |
|---|---|---|---|---|---|
| Logistic Regression L1 | C = 0.1, no class weight | 0.685 | 0.923 | 0.698 | 0.754 / 0.615 |
| Logistic Regression L2 | C ≈ 0.032, no class weight | 0.687 | 0.925 | 0.699 | 0.744 / 0.616 |

Final LR model: **L2** (L1 is statistically equivalent and keeps only 21 of 76 features). Caveat: the model leans strongly on `PageValues` (PR-AUC falls to ≈ 0.34 without it).

## Using this in the team app
All pipelines contain their own preprocessing, so the Streamlit app only needs `model.predict_proba(row)` on a DataFrame with the 17 raw columns (`common.RAW_FEATURES`). Teammates can save their models as `models/<name>.joblib` in the same way, and add them to the `MODELS` dictionary in `app.py`.
