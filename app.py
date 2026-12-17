"""Streamlit app: score card transactions and build a fraud review queue."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
FIGS = ROOT / "reports" / "figures"

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(ROOT / "models" / "fraud_model.joblib")
    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    return model, meta


@st.cache_data
def score(df: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict_proba(df[FEATURES])[:, 1], index=df.index)


model, meta = load_model()
FEATURES = meta["features"]
m = meta["test_metrics"]

st.title("💳 Credit Card Fraud Detector")
st.caption(
    f"Flags likely fraud so an analyst reviews a short list instead of every transaction. "
    f"Model: {meta['model'].replace(' + No fix', ', no resampling')}. On held-out test data it caught {m['recall']:.0%} of frauds, "
    f"and {m['precision']:.0%} of its alerts were real fraud."
)

queue, why, compare = st.tabs(["Review queue", "Why accuracy lies", "Model comparison"])

with queue:
    left, right = st.columns([2, 1])
    with left:
        upload = st.file_uploader(
            "Upload transactions (CSV with columns V1-V28 and Amount). "
            "Leave empty to use 2,998 real test transactions, 98 of them fraud.", type="csv")
    with right:
        threshold = st.slider("Alert threshold", 0.01, 0.99, float(meta["threshold"]), 0.01,
                              help="Lower: catch more fraud, more false alarms. Higher: fewer alerts, more missed fraud.")

    df = pd.read_csv(upload) if upload else pd.read_csv(ROOT / "data" / "sample_transactions.csv")
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing[:8])}{'...' if len(missing) > 8 else ''}")
        st.stop()

    df["fraud_probability"] = score(df).round(4)
    flagged = df["fraud_probability"] >= threshold
    st.metric("Transactions flagged for review", f"{flagged.sum():,} of {len(df):,}")

    if "Class" in df.columns:  # labelled data: show how the threshold plays out
        fraud = df["Class"] == 1
        caught, missed, false_alarms = (flagged & fraud).sum(), (~flagged & fraud).sum(), (flagged & ~fraud).sum()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Frauds caught", f"{caught} of {fraud.sum()}", f"{caught / max(fraud.sum(), 1):.0%} recall", delta_color="off")
        c2.metric("False alarms", f"{false_alarms}", f"{caught / max(flagged.sum(), 1):.0%} of alerts are fraud", delta_color="off")
        c3.metric("Fraud $ caught", f"${df.loc[flagged & fraud, 'Amount'].sum():,.0f}")
        c4.metric("Fraud $ missed", f"${df.loc[~flagged & fraud, 'Amount'].sum():,.0f}")
        if upload is None:
            st.info("This sample keeps every test fraud but only 2,900 of the 56,864 legitimate test transactions, "
                    "so it shows about 20x fewer false alarms than real traffic would. On the full test set at the "
                    f"default threshold: {m['recall']:.0%} of frauds caught, {m['precision']:.0%} of alerts real fraud.")

    show = df[flagged].sort_values("fraud_probability", ascending=False)
    cols = [c for c in ("transaction_id", "fraud_probability", "Amount", "Class") if c in show.columns]
    st.dataframe(show[cols].rename(columns={"Class": "actually fraud (1 = yes)"}), width="stretch", hide_index=True)
    st.download_button("Download review queue", show.to_csv(index=False).encode(), "review_queue.csv", "text/csv")
    st.caption("V1-V28 are anonymised by the bank (PCA), so a real deployment would also explain alerts "
               "with the merchant, location and customer history the bank holds.")

with why:
    st.markdown(
        "Only **0.17%** of the 284,807 transactions are fraud. A model that answers *not fraud* every time "
        "scores **99.8% accuracy** and catches nothing. So this project judges models on **recall** "
        "(how much fraud is caught) and **precision** (how many alerts are real)."
    )
    for name in ("04_accuracy_vs_recall.png", "01_class_imbalance.png"):
        if (FIGS / name).exists():
            st.image(str(FIGS / name), width="stretch")

with compare:
    st.markdown("Logistic Regression and Random Forest, each with four ways to handle the imbalance. "
                "Scores are on the validation set at the default 0.5 threshold.")
    table = ROOT / "reports" / "model_comparison.md"
    if table.exists():
        st.markdown(table.read_text())
    for name in ("05_precision_recall_by_strategy.png", "06_pr_curves.png", "08_threshold_tradeoff.png", "07_confusion_matrix.png"):
        if (FIGS / name).exists():
            st.image(str(FIGS / name), width="stretch")
