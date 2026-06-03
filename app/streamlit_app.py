"""Streamlit demo for the phishing classifier.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.predict import predict

st.set_page_config(page_title="Phishing URL Classifier", page_icon="🛡️")
st.title("🛡️ Phishing URL Classifier")
st.caption(
    "Educational demo. Scores a URL from lexical features only, before the "
    "page is ever visited. Not a substitute for real security tooling."
)

url = st.text_input("URL to check", "http://secure-login.paypal-confirm-42.tk/verify")

if st.button("Analyze") and url.strip():
    try:
        result = predict(url)
    except FileNotFoundError:
        st.error("No trained model found. Run `python -m src.train` first.")
    else:
        verdict = result["prediction"]
        prob = result["phishing_probability"]
        if verdict == "phishing":
            st.error(f"Prediction: PHISHING" + (f"  (p={prob:.2%})" if prob else ""))
        else:
            st.success(f"Prediction: legitimate" + (f"  (phishing p={prob:.2%})" if prob else ""))

        st.subheader("Why — feature values")
        feats = result["features"]
        df = pd.DataFrame({"feature": list(feats.keys()),
                           "value": list(feats.values())})
        st.dataframe(df, use_container_width=True, hide_index=True)
