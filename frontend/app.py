import streamlit as st
import requests
import json
import pandas as pd
import sys
from pathlib import Path

# Add project root to path so we can import config
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
from src.utils.config import CONFIG

API_URL = f"http://{CONFIG['api']['host']}:{CONFIG['api']['port']}"

st.set_page_config(
    page_title=CONFIG['app']['name'],
    page_icon="🧬",
    layout="centered"
)

st.title(f"🧬 {CONFIG['app']['name']}")
st.markdown("Classify DNA sequences into biological functional categories using deep learning.")

# Sidebar
with st.sidebar:
    st.header("System Status")
    try:
        health_resp = requests.get(f"{API_URL}/health", timeout=2)
        if health_resp.status_code == 200:
            st.success("API: Online")
            st.info(f"Loaded Model: {health_resp.json()['model_type'].upper()}")
        else:
            st.error("API: Offline")
    except requests.exceptions.ConnectionError:
        st.error("API: Offline")
        st.caption("Please start the FastAPI backend server first.")
        
    st.divider()
    
    st.header("Model Metrics")
    try:
        metrics_resp = requests.get(f"{API_URL}/metrics", timeout=2)
        if metrics_resp.status_code == 200:
            metrics = metrics_resp.json()
            st.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
            st.metric("F1 Score", f"{metrics['f1_score']*100:.2f}%")
        else:
            st.warning("No metrics found. Train dummy model first.")
    except Exception:
        pass

# Main Content
st.write("### Sequence Analysis")
sample_sequence = "GCTAAATCGATCGGCTAAAATCG"
sequence_input = st.text_area(
    "Enter DNA Sequence (A, T, C, G)", 
    value="",
    placeholder=sample_sequence,
    height=150
)

if st.button("Analyze Sequence", type="primary"):
    if not sequence_input:
        st.warning("Please enter a sequence.")
    else:
        # Client side quick validation
        seq_clean = sequence_input.strip().upper()
        if not all(base in 'ATCG' for base in seq_clean):
            st.error("Invalid sequence! Only A, T, C, G bases are permitted.")
        else:
            with st.spinner("Analyzing with Deep Learning model..."):
                try:
                    res = requests.post(f"{API_URL}/predict", json={"sequence": seq_clean})
                    
                    if res.status_code == 200:
                        data = res.json()
                        st.success(f"Prediction: **{data['predicted_category']}**")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Confidence", f"{data['confidence']*100:.2f}%")
                        with col2:
                            st.metric("Sequence Length Processed", data['sequence_length'])
                            
                        # Probabilities Chart
                        st.subheader("Class Probabilities")
                        probs = data['probabilities']
                        df = pd.DataFrame({
                            "Category": list(probs.keys()),
                            "Probability": list(probs.values())
                        })
                        st.bar_chart(df.set_index("Category"))
                        
                    else:
                        st.error(f"Error {res.status_code}: {res.text}")
                except Exception as e:
                    st.error(f"Failed to connect to backend: {e}")
