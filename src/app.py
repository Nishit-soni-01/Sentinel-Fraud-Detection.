import streamlit as st
import joblib
import os
import numpy as np
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Sentinel-AI Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

# Custom CSS styling
st.markdown("""
    <style>
    .main { padding: 1.5rem; }
    .stMetric { background-color: #1e222d; padding: 15px; border-radius: 10px; border: 1px solid #2d313e; }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model_path = os.path.join('models', 'fraud_model.pkl')
    if not os.path.exists(model_path):
        model_path = os.path.join('..', 'models', 'fraud_model.pkl')
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_model()

# Sidebar Configuration
st.sidebar.title("Sentinel Controls")
threshold = st.sidebar.slider("Fraud Alert Threshold", min_value=0.0, max_value=1.0, value=0.22, step=0.01)

st.sidebar.subheader("System Status")
if model:
    st.sidebar.success("🟢 Model Engine: Loaded")
else:
    st.sidebar.error("🔴 Model Engine: Not Found")

# Initialize Session States
if "history" not in st.session_state:
    st.session_state.history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None

# Header
st.title("🛡️ Sentinel-AI Fraud Detection System")
st.caption("Real-time transaction anomaly inference engine")

if not model:
    st.error("❌ Model file `models/fraud_model.pkl` not found. Please run `python src/train.py` first.")
    st.stop()

# Layout Tabs
tab1, tab2 = st.tabs(["⚡ Single Inference", "📊 Transaction Audit Log"])

with tab1:
    col1, col2 = st.columns([1, 1], gap="medium")

    with col1:
        st.subheader("Transaction Input")
        input_mode = st.radio("Simulation Mode", ["🚀 Quick Simulation", "🎛️ Manual Parameters Customization"], horizontal=True)

        if input_mode == "🚀 Quick Simulation":
            features = np.random.rand(20)
            st.info("Generated 20 synthetic normalized transaction features.")
        else:
            st.write("Adjust Key Normalized Features:")
            f1 = st.slider("Feature V1 (Amount Index)", 0.0, 1.0, 0.45)
            f2 = st.slider("Feature V2 (Location Variance)", 0.0, 1.0, 0.82)
            f3 = st.slider("Feature V3 (Device Hash Risk)", 0.0, 1.0, 0.15)
            features = np.array([f1, f2, f3] + list(np.random.rand(17)))

        if st.button("Analyze Transaction", use_container_width=True, type="primary"):
            prob = float(model.predict_proba(features.reshape(1, -1))[0][1])
            is_fraud = prob >= threshold

            # Store result in session state
            st.session_state.latest_result = {
                "prob": prob,
                "is_fraud": is_fraud,
                "threshold": threshold
            }

            # Save to log
            st.session_state.history.append({
                "Risk Score": round(prob, 3),
                "Status": "FLAGGED" if is_fraud else "CLEARED",
                "Threshold": threshold
            })

    with col2:
        st.subheader("Risk Analysis & Assessment")
        
        if st.session_state.latest_result is not None:
            res = st.session_state.latest_result
            prob = res["prob"]
            is_fraud = res["is_fraud"]
            curr_threshold = res["threshold"]

            m1, m2 = st.columns(2)
            m1.metric("Calculated Risk Score", f"{prob:.2%}")
            m2.metric(
                "Decision Verdict", 
                "FLAGGED" if is_fraud else "CLEARED", 
                delta="ALERT" if is_fraud else "SAFE", 
                delta_color="inverse"
            )

            st.write("**Risk Spectrum:**")
            st.progress(prob)

            if is_fraud:
                st.error(f"🚩 **FRAUD DETECTED**\nTransaction exceeds configured threshold of `{curr_threshold:.2f}`.")
            else:
                st.success(f"🟢 **TRANSACTION CLEARED**\nTransaction is within acceptable security parameters (`<{curr_threshold:.2f}`).")
        else:
            st.info("Click **Analyze Transaction** to execute model inference.")

with tab2:
    st.subheader("Audit Log & Recent Runs")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history)
        st.dataframe(df, use_container_width=True)
        if st.button("Clear Log"):
            st.session_state.history = []
            st.session_state.latest_result = None
            st.rerun()
    else:
        st.write("No transactions evaluated in this session yet.")