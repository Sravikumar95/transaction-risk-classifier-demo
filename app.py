"""Streamlit interface for the synthetic transaction risk classifier."""

import pandas as pd
import streamlit as st

from src.data import FEATURES, make_dataset
from src.model import explain_prediction, train_models

st.set_page_config(page_title="Transaction Risk Classifier", page_icon="📊", layout="wide")
st.title("Transaction Risk Classifier")
st.caption("Synthetic learning demo · no real payment data · not for real decisions")
st.warning(
    "This project uses invented records and an invented label rule. Its scores do not measure real fraud risk and must not be used for actual transactions."
)

with st.sidebar:
    st.header("Demo settings")
    rows = st.slider("Synthetic records", min_value=2000, max_value=12000, value=6000, step=1000)
    seed = st.number_input("Random seed", min_value=1, max_value=99999, value=197, step=1)

@st.cache_data(show_spinner="Generating synthetic records…")
def get_data(n: int, random_state: int):
    return make_dataset(n, random_state)

@st.cache_resource(show_spinner="Training and evaluating models…")
def get_models(data: pd.DataFrame, random_state: int):
    return train_models(data, random_state)

frame = get_data(rows, int(seed))
results = get_models(frame, int(seed))

st.subheader("Understand the data")
col1, col2, col3 = st.columns(3)
col1.metric("Synthetic records", f"{len(frame):,}")
col2.metric("Positive labels", f"{frame['elevated_risk'].mean():.1%}")
col3.metric("Inputs", str(len(FEATURES)))
with st.expander("Show sample records"):
    st.dataframe(frame.head(12), width="stretch")

st.subheader("Compare models on a held-out split")
comparison = pd.DataFrame(
    [{"Model": result.name, **result.metrics} for result in results]
).set_index("Model")
comparison["No-skill AP baseline"] = results[0].no_skill_average_precision
st.dataframe(comparison.style.format("{:.3f}"), width="stretch")
st.caption("The no-skill average precision baseline is the positive rate in the held-out test split. The test split is held out from fitting. Threshold is 0.50. Metrics are for this synthetic sample only.")

selected_name = st.selectbox("Inspect model", [result.name for result in results])
selected = next(result for result in results if result.name == selected_name)
cm1, cm2 = st.columns([1, 2])
with cm1:
    st.markdown("**Confusion matrix**")
    st.dataframe(
        pd.DataFrame(selected.matrix, index=["Actual typical", "Actual elevated"], columns=["Predicted typical", "Predicted elevated"]),
        width="stretch",
    )
with cm2:
    st.markdown("**Precision and recall**")
    st.bar_chart(comparison[["Precision", "Recall"]])

st.subheader("Try one example")
with st.form("example"):
    a, b, c = st.columns(3)
    amount = a.number_input("Amount (invented units)", min_value=1.0, max_value=5000.0, value=120.0, step=10.0)
    account_age_days = b.number_input("Account age (days)", min_value=1, max_value=4000, value=365)
    hour = c.slider("Hour of day", min_value=0, max_value=23, value=14)
    d, e, f = st.columns(3)
    device_mismatch = d.selectbox("Device differs from usual?", [0, 1], format_func=lambda value: "No" if value == 0 else "Yes")
    country_mismatch = e.selectbox("Country differs from usual?", [0, 1], format_func=lambda value: "No" if value == 0 else "Yes")
    card_present = f.selectbox("Card present?", [0, 1], format_func=lambda value: "No" if value == 0 else "Yes")
    channel = st.selectbox("Channel", ["web", "mobile", "in_person"])
    submitted = st.form_submit_button("Score example")

if submitted:
    row = pd.DataFrame(
        [{"amount": amount, "account_age_days": account_age_days, "hour": hour,
          "device_mismatch": device_mismatch, "country_mismatch": country_mismatch,
          "card_present": card_present, "channel": channel}]
    )
    score = float(selected.pipeline.predict_proba(row[FEATURES])[:, 1][0])
    st.metric("Model score for the synthetic elevated-risk label", f"{score:.3f}")
    st.caption("This 0 to 1 value is an uncalibrated model score, not a probability. Class weighting can shift the model scores.")
    st.markdown("**Simple local comparison to training-typical inputs**")
    st.dataframe(explain_prediction(selected.pipeline, row, selected.reference_values), width="stretch")
    st.caption("Each row changes one input to its training-split median or most common channel and compares the model score. This is not causal and is not a formal feature attribution method.")

