import streamlit as st
import requests

st.title("My Scratch ML Model Prediction App")
st.write("This app runs entirely on a custom Logistic Regression model built completely from scratch.")

feat1 = st.number_input("Input 1 (e.g., Age)", min_value=0.0, max_value=100.0, value=25.0)
feat2 = st.number_input("Input 2 (e.g., Income)", min_value=0.0, value=50000.0)

if st.button("Predict Outcome"):
    payload = {"features": [feat1, feat2]}
    try:
        response = requests.post("http://127.0.0.1:8001/predict", json=payload)
        result = response.json()
        if "prediction" in result:
            st.subheader("Result:")
            if result["prediction"] == 1:
                st.success("Outcome: Positive / Approved (1)")
            else:
                st.error("Outcome: Negative / Rejected (0)")
        else:
            st.error(f"Error: {result.get('error')}")
    except Exception:
        st.error("Could not connect to the server. Please ensure app.py is running.")