"""
Purchase Intention Predictor - Streamlit app
Model: tuned Gradient Boosting classifier (best of 4 candidate models, see "Model & insights" tab)
Run:   streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from features import MONTHS, VISITOR_TYPES, prepare

BASE = Path(__file__).parent
st.set_page_config(page_title="Purchase Intention Predictor", page_icon="🛒", layout="wide")


# ----------------------------------------------------------------------------- resources
@st.cache_resource(show_spinner=False)
def load_model():
    bundle = joblib.load(BASE / "model" / "gb_purchase_model.joblib")
    return bundle["model"], float(bundle["threshold"]), list(bundle["features"])


@st.cache_data(show_spinner=False)
def load_baseline():
    return json.load(open(BASE / "model" / "baselines.json"))


model, MODEL_THR, FEATURES = load_model()
BASELINE = load_baseline()["baseline"]


def score_frame(raw_df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(prepare(raw_df)[FEATURES])[:, 1]


# ----------------------------------------------------------------------------- presets
PRESETS = {
    "Window shopper": dict(Administrative=0, Administrative_Duration=0.0, Informational=0, Informational_Duration=0.0,
                           ProductRelated=4, ProductRelated_Duration=90.0, BounceRates=0.05, ExitRates=0.09,
                           PageValues=0.0, SpecialDay=0.0, Month="Mar", VisitorType="Returning_Visitor", Weekend=False,
                           TrafficType=2, Region=1, Browser=2, OperatingSystems=2),
    "Engaged browser": dict(Administrative=2, Administrative_Duration=60.0, Informational=1, Informational_Duration=40.0,
                            ProductRelated=30, ProductRelated_Duration=1100.0, BounceRates=0.01, ExitRates=0.03,
                            PageValues=0.0, SpecialDay=0.0, Month="May", VisitorType="Returning_Visitor", Weekend=False,
                            TrafficType=2, Region=1, Browser=2, OperatingSystems=2),
    "High-intent buyer": dict(Administrative=4, Administrative_Duration=150.0, Informational=1, Informational_Duration=60.0,
                              ProductRelated=45, ProductRelated_Duration=1800.0, BounceRates=0.0, ExitRates=0.015,
                              PageValues=28.0, SpecialDay=0.0, Month="Nov", VisitorType="New_Visitor", Weekend=False,
                              TrafficType=2, Region=1, Browser=2, OperatingSystems=2),
}
DEFAULTS = dict(PRESETS["Engaged browser"])


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[f"in_{k}"] = v


for k, v in DEFAULTS.items():
    st.session_state.setdefault(f"in_{k}", v)

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🛒 Purchase Intention")
    st.caption("Gradient Boosting classifier trained on 12,205 browsing sessions (UCI Online Shoppers dataset).")
    st.subheader("Decision threshold")
    mode = st.radio(
        "Operating point",
        ["Balanced (best F1)", "Catch more buyers (high recall)", "Custom"],
        help="Higher threshold = fewer, more confident 'will buy' flags. Lower = catches more buyers but more false alarms.")
    if mode.startswith("Balanced"):
        THR = MODEL_THR
        st.caption(f"Threshold **{THR:.2f}** → on held-out test data: precision ≈ 67%, recall ≈ 70%, F1 ≈ 0.68")
    elif mode.startswith("Catch"):
        THR = 0.50
        st.caption("Threshold **0.50** → on held-out test data: precision ≈ 56%, recall ≈ 83%, F1 ≈ 0.67")
    else:
        THR = st.slider("Custom threshold", 0.05, 0.95, float(round(MODEL_THR, 2)), 0.01)
    st.divider()
    st.caption("ℹ️ The model is trained with class weighting, so the score is a **ranking score** (higher = more likely to buy), "
               "not a literal probability. Overall only ~15.6% of sessions convert.")

st.title("Online Shopping Purchase Intention Predictor")
tab_single, tab_batch, tab_model = st.tabs(["🔮 Predict a session", "📂 Batch scoring", "📊 Model & insights"])

# ----------------------------------------------------------------------------- tab 1: single session
with tab_single:
    st.markdown("Describe a browsing session and see how likely it is to end in a purchase.")
    pc = st.columns([1, 1, 1, 3])
    for col, name in zip(pc[:3], PRESETS):
        col.button(name, on_click=apply_preset, args=(name,))

    left, mid, right = st.columns(3)
    with left:
        st.subheader("Pages visited")
        st.number_input("Account / admin pages", 0, 30, key="in_Administrative")
        st.number_input("Admin time (sec)", 0.0, 5000.0, step=10.0, key="in_Administrative_Duration")
        st.number_input("Informational pages", 0, 30, key="in_Informational")
        st.number_input("Informational time (sec)", 0.0, 5000.0, step=10.0, key="in_Informational_Duration")
        st.number_input("Product pages", 0, 800, key="in_ProductRelated")
        st.number_input("Product time (sec)", 0.0, 70000.0, step=30.0, key="in_ProductRelated_Duration")
    with mid:
        st.subheader("Engagement signals")
        st.number_input("Bounce rate", 0.0, 0.2, step=0.005, format="%.3f", key="in_BounceRates",
                        help="Share of visits to the pages in this session that left after one page.")
        st.number_input("Exit rate", 0.0, 0.2, step=0.005, format="%.3f", key="in_ExitRates",
                        help="Share of views of the pages in this session that were the last in a visit.")
        st.number_input("Page value", 0.0, 400.0, step=1.0, key="in_PageValues",
                        help="Average value of the pages visited, from analytics (based on past conversions). 0 for most sessions.")
        st.select_slider("Closeness to a special day", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], key="in_SpecialDay",
                         help="1.0 = session is right next to e.g. Valentine's / Mother's Day.")
    with right:
        st.subheader("Visitor & context")
        st.selectbox("Month", MONTHS, key="in_Month")
        st.selectbox("Visitor type", VISITOR_TYPES, key="in_VisitorType")
        st.checkbox("Weekend session", key="in_Weekend")
        st.selectbox("Traffic source (type ID)", list(range(1, 21)), key="in_TrafficType")
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Region", list(range(1, 10)), key="in_Region")
        c2.selectbox("Browser", list(range(1, 14)), key="in_Browser")
        c3.selectbox("OS", list(range(1, 9)), key="in_OperatingSystems")

    cols = list(DEFAULTS.keys())
    row = {c: st.session_state[f"in_{c}"] for c in cols}
    row["Weekend"] = int(bool(row["Weekend"]))
    sess = pd.DataFrame([row])
    score = float(score_frame(sess)[0])

    st.divider()
    r1, r2 = st.columns([1, 1.4])
    with r1:
        verdict = "✅ Likely to purchase" if score >= THR else ("🟡 Possible purchase" if score >= THR * 0.5 else "❌ Unlikely to purchase")
        st.metric("Purchase propensity score", f"{score:.1%}")
        st.subheader(verdict)
        fig, ax = plt.subplots(figsize=(5, 1.0))
        ax.barh([0], [1], color="#e6e6e6", height=0.5)
        ax.barh([0], [score], color="#2e9e6b" if score >= THR else "#e8a33d" if score >= THR * 0.5 else "#d9534f", height=0.5)
        ax.axvline(THR, color="k", ls="--", lw=1.2); ax.text(THR, 0.45, "threshold", ha="center", fontsize=8)
        ax.set_xlim(0, 1); ax.set_yticks([]); ax.set_xticks([0, .25, .5, .75, 1]); ax.tick_params(labelsize=8)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        st.pyplot(fig); plt.close(fig)
        st.caption("Compared with a typical session, the app shows which inputs push this score up or down →")
    with r2:
        st.markdown("**What is driving this score?**")
        groups = {
            "Page value": ["PageValues"], "Exit & bounce rates": ["ExitRates", "BounceRates"],
            "Product-page browsing": ["ProductRelated", "ProductRelated_Duration"],
            "Admin pages": ["Administrative", "Administrative_Duration"],
            "Informational pages": ["Informational", "Informational_Duration"],
            "Month": ["Month"], "Visitor type": ["VisitorType"], "Special-day closeness": ["SpecialDay"],
            "Weekend": ["Weekend"], "Traffic source / region / device": ["TrafficType", "Region", "Browser", "OperatingSystems"],
        }
        variants = []
        for g, cs in groups.items():
            v = sess.copy()
            for c in cs: v[c] = BASELINE[c]
            variants.append(v)
        base_scores = score_frame(pd.concat(variants, ignore_index=True))
        impact = pd.Series(score - base_scores, index=list(groups)).sort_values()
        impact = impact[impact.abs() > 0.002]
        if impact.empty:
            st.info("This session looks like a typical session, so no single factor stands out.")
        else:
            fig, ax = plt.subplots(figsize=(6, 0.42 * len(impact) + 0.8))
            ax.barh(impact.index, impact.values * 100, color=["#2e9e6b" if v > 0 else "#d9534f" for v in impact.values])
            ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("Change in score vs. a typical session (percentage points)")
            ax.tick_params(labelsize=9)
            for s in ("top", "right"): ax.spines[s].set_visible(False)
            st.pyplot(fig); plt.close(fig)
            st.caption("Green = raises the score, red = lowers it. Each bar resets that input group to the dataset's typical value and re-scores the session.")

    with st.expander("Engineered features used by the model"):
        st.dataframe(prepare(sess)[FEATURES].T.rename(columns={0: "value"}).astype(str))

# ----------------------------------------------------------------------------- tab 2: batch
with tab_batch:
    st.markdown("Upload a CSV of sessions (same columns as the original dataset; `Revenue` is optional and, if present, "
                "is used to evaluate the model).")
    sample_path = BASE / "data" / "sample_sessions.csv"
    c1, c2 = st.columns([1, 1])
    c1.download_button("⬇️ Download sample CSV (300 sessions)", sample_path.read_bytes(), "sample_sessions.csv", "text/csv")
    use_sample = c2.checkbox("Use the sample file instead of uploading")
    up = st.file_uploader("CSV file", type="csv")
    df_in = pd.read_csv(sample_path) if use_sample else (pd.read_csv(up) if up else None)

    if df_in is not None:
        try:
            scores = score_frame(df_in)
        except Exception as e:
            st.error(f"Could not score this file: {e}")
        else:
            out = df_in.copy()
            out["purchase_score"] = scores.round(4)
            out["predicted_purchase"] = (scores >= THR).astype(int)
            m1, m2, m3 = st.columns(3)
            m1.metric("Sessions scored", f"{len(out):,}")
            m2.metric("Flagged as likely buyers", f"{int(out.predicted_purchase.sum()):,}")
            m3.metric("Share flagged", f"{out.predicted_purchase.mean():.1%}")

            fig, ax = plt.subplots(figsize=(7, 2.8))
            ax.hist(scores, bins=40, color="#8da0cb"); ax.axvline(THR, color="k", ls="--")
            ax.set_xlabel("Purchase propensity score"); ax.set_ylabel("sessions")
            for s in ("top", "right"): ax.spines[s].set_visible(False)
            st.pyplot(fig); plt.close(fig)

            if "Revenue" in out.columns:
                y = out["Revenue"].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0}).astype(int)
                p = out["predicted_purchase"]
                st.markdown("**Evaluation against the `Revenue` column** (note: the sample file includes sessions the model was trained on, so scores look optimistic).")
                e = st.columns(5)
                e[0].metric("ROC-AUC", f"{roc_auc_score(y, scores):.3f}")
                e[1].metric("Precision", f"{precision_score(y, p, zero_division=0):.2f}")
                e[2].metric("Recall", f"{recall_score(y, p, zero_division=0):.2f}")
                e[3].metric("F1", f"{f1_score(y, p, zero_division=0):.2f}")
                e[4].metric("Accuracy", f"{accuracy_score(y, p):.2f}")
                cm = pd.DataFrame(confusion_matrix(y, p, labels=[0, 1]), index=["Actual: no buy", "Actual: buy"],
                                  columns=["Pred: no buy", "Pred: buy"])
                st.dataframe(cm)

            st.markdown("**Top 20 sessions by score**")
            st.dataframe(out.sort_values("purchase_score", ascending=False).head(20))
            st.download_button("⬇️ Download scored CSV", out.to_csv(index=False).encode(), "scored_sessions.csv", "text/csv")

# ----------------------------------------------------------------------------- tab 3: model & insights
with tab_model:
    st.subheader("Why Gradient Boosting?")
    st.markdown(
        "Eight model families were compared (Gradient Boosting, Decision Tree, Logistic Regression L1/L2/balanced, LDA, SVC, Naive Bayes). "
        "All used a stratified 80/20 split of the 12,205 de-duplicated sessions (2,441 test sessions, 382 buyers, seed 42), so the numbers are directly comparable. "
        "**Gradient Boosting ranks first on cross-validated PR-AUC and on both test metrics.**")
    comp = pd.DataFrame([
        ["Gradient Boosting (tuned) ⭐", "Ours", 0.746, 0.936, 0.750, 0.669],
        ["Decision Tree", "NB-vs-DT report", 0.718, 0.926, 0.701, 0.643],
        ["Logistic Regression L2", "Screenshot", 0.687, 0.925, 0.699, 0.638],
        ["Logistic Regression L1", "Screenshot", 0.685, 0.923, 0.698, 0.657],
        ["LDA", "NB+LDA report", 0.686, 0.922, 0.694, 0.667],
        ["Logistic Regression (balanced)", "Ours", np.nan, 0.927, 0.688, 0.663],
        ["SVC (RBF)", "Ours", 0.662, 0.908, 0.645, 0.630],
        ["Gaussian Naive Bayes", "NB+LDA report", 0.555, 0.868, 0.572, 0.487],
    ], columns=["Model", "Source", "CV PR-AUC", "Test ROC-AUC", "Test PR-AUC", "Test F1 @0.5"])
    st.dataframe(comp.style.format({c: "{:.3f}" for c in comp.columns[2:]}, na_rep="n/a")
                 .highlight_max(subset=["CV PR-AUC", "Test ROC-AUC", "Test PR-AUC"], color="#cdeccd"),
                 hide_index=True)
    st.image(str(BASE / "assets" / "model_comparison_all.png"))
    st.caption("CV PR-AUC is the 5-fold mean on the training set (model selection). Test metrics come from the held-out set. "
               "Rows marked 'report' or 'screenshot' are numbers taken from your teammates' results, not re-run by this app. "
               "F1 is shown at the default 0.5 threshold for all models (the app itself defaults to a tuned 0.75 threshold for gradient boosting).")
    st.info("**Is the gain from the algorithm or from extra features?** Re-running on the same split, Gradient Boosting with only the simple feature set used in the other reports "
            "(raw columns + total pages, total duration, average time per page) scores ROC-AUC 0.936 / PR-AUC 0.759, the same as with our 17 extra engineered features. "
            "So the advantage comes from the algorithm, which can capture sharp thresholds (e.g. page value > 0) and interactions that linear and Gaussian models cannot. "
            "On our features LDA reaches PR-AUC 0.713 and a depth-7 tree 0.696, still below gradient boosting.")

    st.subheader("Tuned model")
    st.code("GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, min_samples_leaf=10,\n"
            "                           subsample=0.8, max_features='sqrt')  # class-balanced sample weights, 5-fold CV on PR-AUC", language="python")

    a, b = st.columns(2)
    a.image(str(BASE / "assets" / "eval_01_roc_pr_cm.png"), caption="ROC, precision-recall and confusion matrix (test set)")
    b.image(str(BASE / "assets" / "eval_03_lift.png"), caption="Lift by decile: top 10% of scored sessions convert ~5× the average rate")
    a, b = st.columns(2)
    a.image(str(BASE / "assets" / "interp_02_permutation.png"), caption="Permutation importance (test set)")
    b.image(str(BASE / "assets" / "eda_04_conversion_by_cat.png"), caption="Conversion rate by month, visitor type, traffic, etc.")

    st.subheader("What drives purchases")
    st.markdown("""
- **Page value is the strongest signal.** Sessions with page value > 0 convert at ~56% versus ~4% when it is 0.
- **Seasonality:** November (25%) and October (21%) convert best; February (<2%) worst.
- **Low exit and bounce rates** and **more time on product pages** raise the score.
- **New visitors** convert more often (25%) than returning visitors (14%), though returning visitors are most of the traffic.
- Weekend sessions convert slightly more (17.5% vs 15.1%).
""")
    st.warning("**Caveat on page value:** it is computed by the analytics platform from historical conversions, so it can partly encode the outcome and "
               "may not be available early in a live session. Without any page-value features the model's ROC-AUC falls from 0.936 to 0.788 "
               "(PR-AUC 0.75 → 0.38), which is the more realistic expectation for mid-session predictions.")
