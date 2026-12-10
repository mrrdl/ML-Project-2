# Purchase Intention Predictor (Streamlit)

Web app built on the best of four candidate models: the tuned **Gradient Boosting** classifier
(ROC-AUC 0.936, PR-AUC 0.75 on held-out test data).

## Run locally
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```
Then open http://localhost:8501.

## Deploy free on Streamlit Community Cloud
1. Push this folder to a GitHub repo (keep `model/`, `assets/`, `data/`).
2. On share.streamlit.io choose the repo and `app.py` as the entry point.

## Features
* **Predict a session** - enter session details (or click a preset), get a purchase score, verdict and a "what's driving this score" chart.
* **Batch scoring** - upload a CSV with the original dataset columns, get scores, metrics (if `Revenue` is present) and a downloadable result.
* **Model & insights** - model comparison, metrics plots and key findings.

## Notes
* `scikit-learn` is pinned to the version used for training (1.9.1) because the saved model is a pickle.
* The score comes from a class-weighted model, so treat it as a ranking score rather than a literal probability.
* Page value comes from analytics history and may not exist early in a live session; without it ROC-AUC falls to ~0.79.

## Files
```
app.py            Streamlit UI
features.py       feature engineering (identical to training)
model/            gb_purchase_model.joblib, baselines.json
assets/           plots shown in the app
data/             sample_sessions.csv
```
