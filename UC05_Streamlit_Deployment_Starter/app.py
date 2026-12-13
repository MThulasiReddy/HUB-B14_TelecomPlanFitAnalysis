"""
UC05 Telecom Customer Plan Fit & Retention
Streamlit decision-support application.

Place the exported model artifacts in the same folder as app.py:
- churn_model.pkl (selected Logistic Regression model)
- churn_preprocessor.pkl
- usage_regression_model.pkl
- regression_preprocessor.pkl
- kmeans_model.pkl
- kmeans_scaler.pkl
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Telecom Plan Fit & Retention",
    page_icon="📶",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    """Load trained models and preprocessing objects once per app session."""
    required = {
        "churn_model": "churn_model.pkl",
        "churn_preprocessor": "churn_preprocessor.pkl",
        "usage_model": "usage_regression_model.pkl",
        "usage_preprocessor": "regression_preprocessor.pkl",
        "kmeans_model": "kmeans_model.pkl",
        "kmeans_scaler": "kmeans_scaler.pkl",
    }
    missing = [filename for filename in required.values()
               if not (APP_DIR / filename).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model artifact(s): " + ", ".join(missing) +
            ". Export them from the executed notebook and place them beside app.py."
        )
    return {key: joblib.load(APP_DIR / filename)
            for key, filename in required.items()}

st.title("📶 Telecom Customer Plan Fit & Retention")
st.caption(
    "Decision-support prototype | Estimates churn risk and next-month data usage. "
    "Predictions are not guarantees and require human review."
)

try:
    artifacts = load_artifacts()
except Exception as exc:
    st.error(str(exc))
    st.info("See README_DEPLOYMENT.md for the exact export and setup instructions.")
    st.stop()

churn_model = artifacts["churn_model"]
churn_preprocessor = artifacts["churn_preprocessor"]
usage_model = artifacts["usage_model"]
usage_preprocessor = artifacts["usage_preprocessor"]
kmeans_model = artifacts["kmeans_model"]
kmeans_scaler = artifacts["kmeans_scaler"]

st.sidebar.header("Customer details")
with st.sidebar.form("customer_form"):
    region = st.selectbox("Region", ["Central", "East", "North", "South", "West"])
    plan_type = st.selectbox("Plan type", ["Basic", "Standard", "Premium", "Unlimited"])
    contract_type = st.selectbox(
        "Contract type", ["Prepaid", "Month-to-month", "Annual", "Two-year"]
    )
    source_channel = st.selectbox(
        "Source channel", ["Mobile App", "Web Portal", "Retail Store", "Call Center"]
    )
    tenure_months = st.number_input("Tenure (months)", 1, 240, 24)
    monthly_fee_inr = st.number_input("Monthly fee (INR)", 0.0, 10000.0, 499.0, 10.0)
    data_allowance_gb = st.number_input("Data allowance (GB)", 0.0, 1000.0, 30.0, 1.0)
    data_usage_gb = st.number_input("Current data usage (GB)", 0.0, 500.0, 20.0, 0.5)
    voice_minutes = st.number_input("Voice minutes", 0.0, 5000.0, 300.0, 10.0)
    dropped_call_rate_pct = st.number_input("Dropped call rate (%)", 0.0, 100.0, 2.0, 0.1)
    avg_download_mbps = st.number_input("Average download speed (Mbps)", 0.0, 2000.0, 50.0, 1.0)
    network_outage_minutes_30d = st.number_input("Network outage minutes (last 30 days)", 0.0, 43200.0, 10.0, 1.0)
    support_contacts_30d = st.number_input("Support contacts (last 30 days)", 0, 50, 1)
    bill_late_days = st.number_input("Bill late days", 0, 90, 0)
    satisfaction_score_1_to_5 = st.select_slider(
        "Satisfaction score", options=[1, 2, 3, 4, 5], value=3
    )
    snapshot_month_num = st.selectbox("Snapshot month (2025)", list(range(1, 13)), index=11)
    submitted = st.form_submit_button("Predict customer outcomes", type="primary")

feature_columns = [
    "region", "plan_type", "contract_type", "source_channel",
    "tenure_months", "monthly_fee_inr", "data_allowance_gb",
    "data_usage_gb", "voice_minutes", "dropped_call_rate_pct",
    "avg_download_mbps", "network_outage_minutes_30d",
    "support_contacts_30d", "bill_late_days",
    "satisfaction_score_1_to_5", "snapshot_month_num"
]

if submitted:
    customer = pd.DataFrame([{
        "region": region,
        "plan_type": plan_type,
        "contract_type": contract_type,
        "source_channel": source_channel,
        "tenure_months": tenure_months,
        "monthly_fee_inr": monthly_fee_inr,
        "data_allowance_gb": data_allowance_gb,
        "data_usage_gb": data_usage_gb,
        "voice_minutes": voice_minutes,
        "dropped_call_rate_pct": dropped_call_rate_pct,
        "avg_download_mbps": avg_download_mbps,
        "network_outage_minutes_30d": network_outage_minutes_30d,
        "support_contacts_30d": support_contacts_30d,
        "bill_late_days": bill_late_days,
        "satisfaction_score_1_to_5": satisfaction_score_1_to_5,
        "snapshot_month_num": snapshot_month_num
    }], columns=feature_columns)

    # Use exactly the preprocessing fitted during notebook training.
    churn_x = churn_preprocessor.transform(customer)
    usage_x = usage_preprocessor.transform(customer)

    churn_probability = float(churn_model.predict_proba(churn_x)[0, 1])
    predicted_usage = float(usage_model.predict(usage_x)[0])

    st.subheader("Prediction results")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Estimated churn probability", f"{churn_probability:.1%}")
        st.progress(min(max(churn_probability, 0.0), 1.0))
        if churn_probability >= 0.5:
            st.warning("Higher estimated churn risk. Consider human review.")
        else:
            st.success("Lower estimated churn risk relative to the model score.")
    with col2:
        st.metric("Predicted next-month data usage", f"{predicted_usage:.2f} GB")
        difference = predicted_usage - data_allowance_gb
        if difference > 0:
            st.warning(f"Predicted usage is {difference:.2f} GB above the current allowance.")
        else:
            st.info(f"Predicted usage is {abs(difference):.2f} GB below the current allowance.")

    # KMeans segmentation uses the same five features and scaler as notebook training.
    segment_features = pd.DataFrame([{
        "data_usage_gb": data_usage_gb,
        "voice_minutes": voice_minutes,
        "monthly_fee_inr": monthly_fee_inr,
        "support_contacts_30d": support_contacts_30d,
        "avg_download_mbps": avg_download_mbps
    }])
    segment_scaled = kmeans_scaler.transform(segment_features)
    segment = int(kmeans_model.predict(segment_scaled)[0])
    st.metric("KMeans usage segment", f"Segment {segment}")

    st.caption(
        "The 0.5 threshold is a display convention, not the 8% review-capacity rule. "
        "Operational prioritization should rank all eligible customers by probability "
        "and select the highest-risk 8%."
    )

st.divider()
st.subheader("About this prototype")
st.write(
    "The churn model was selected using validation PR-AUC and evaluated on the "
    "November–December 2025 test period. The regression model estimates next-month "
    "data usage. KMeans assigns a descriptive usage segment. The app does not send "
    "offers, contact customers, or establish that an intervention prevents churn."
)
