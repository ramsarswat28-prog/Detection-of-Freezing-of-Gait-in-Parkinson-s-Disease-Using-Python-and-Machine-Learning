
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Freezing of Gait Detection",
    page_icon="🚶",
    layout="wide"
)

@st.cache_resource
def load_model():
    bundle = joblib.load("gait_model_bundle.pkl")
    return bundle["model"], bundle["feature_names"]

model, feature_names = load_model()

st.title("Freezing of Gait Detection")
st.subheader("Parkinson's Disease Movement Analysis")

st.write(
    "Upload a CSV file containing the 36 extracted movement features "
    "to predict Normal Movement or Freezing."
)

st.info(
    "This project is for educational purposes only. "
    "It is not a medical diagnostic tool."
)

uploaded_file = st.file_uploader(
    "Upload feature CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    missing = [col for col in feature_names if col not in data.columns]

    if missing:
        st.error("Some required feature columns are missing.")
        st.write("Missing columns:", missing)
    else:
        X = data[feature_names]
        predictions = model.predict_proba(X)

        class_2_index = list(model.classes_).index(2)
        fog_probability = predictions[:, class_2_index]

        results = data.copy()
        results["FoG Probability"] = fog_probability
        results["Prediction"] = [
            "Freezing Movement" if p >= 0.20
            else "Normal Movement"
            for p in fog_probability
        ]

        st.success("Prediction completed!")
        st.dataframe(results, use_container_width=True)

        st.write("### Prediction Summary")
        st.bar_chart(results["Prediction"].value_counts())

        csv = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Predictions",
            csv,
            "gait_predictions.csv",
            "text/csv"
        )
