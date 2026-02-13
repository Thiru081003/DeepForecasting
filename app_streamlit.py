# app_streamlit.py
import streamlit as st
import numpy as np
import requests
import json

st.title("Time Series Attention Model — Demo")

seq_len = st.slider("Sequence length", min_value=5, max_value=200, value=20)
input_dim = st.number_input("Input features", min_value=1, value=5)

st.write("Enter a random seed or click generate")
seed = st.number_input("seed", value=42)
if st.button("Generate random sequence"):
    rng = np.random.RandomState(seed)
    seq = rng.randn(seq_len, input_dim).tolist()
    st.json(seq)

st.text("Or paste your sequence (JSON list of lists):")
seq_text = st.text_area("sequence")

if st.button("Call API"):
    try:
        seq = json.loads(seq_text)
        if not isinstance(seq, list):
            st.error("Sequence must be a JSON list of lists.")
        else:
            res = requests.post("http://localhost:8000/predict", json={"sequence": seq}, timeout=10)
            st.success(f"Prediction: {res.json()}")
    except Exception as e:
        st.error(str(e))
