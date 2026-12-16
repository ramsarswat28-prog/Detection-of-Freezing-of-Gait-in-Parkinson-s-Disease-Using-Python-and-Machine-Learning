import streamlit as st
import pandas as pd
import joblib

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="FoG Detection | Movement Analysis",
    page_icon="🚶",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# PROFESSIONAL UI STYLING
# ---------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #0b1220 0%, #101b2d 55%, #13243a 100%);
        color: #f4f7fb;
    }
    [data-testid="stSidebar"] {
        background: #0a1423;
        border-right: 1px solid rgba(148, 163, 184, 0.18);
    }
    [data-testid="stSidebar"] * {
        color: #e7eef8;
    }
    .hero {
        padding: 28px 30px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 20px;
        background: linear-gradient(115deg, rgba(25, 48, 77, .98), rgba(16, 35, 58, .96));
        margin-bottom: 22px;
    }
    .eyebrow {
        color: #7dd3fc;
        text-transform: uppercase;
        letter-spacing: 2px;
        font-size: 12px;
        font-weight: 700;
    }
    .hero h1 {
        color: #ffffff;
        font-size: clamp(28px, 4vw, 42px);
        margin: 8px 0 6px 0;
        font-weight: 800;
    }
    .hero p {
        color: #c7d5e6;
        font-size: 15px;
        margin: 0;
    }
    .section-title {
        color: #f8fafc;
        font-size: 22px;
        font-weight: 700;
        margin: 18px 0 12px 0;
    }
    .info-card {
        background: rgba(22, 39, 61, .92);
        border: 1px solid rgba(148, 163, 184, .20);
        border-radius: 16px;
        padding: 18px 20px;
        min-height: 112px;
    }
    .info-label {
        color: #9fb2c9;
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .info-value {
        color: #ffffff;
        font-size: 25px;
        font-weight: 800;
        margin-top: 8px;
    }
    .muted {
        color: #a9bbcf;
        font-size: 13px;
    }
    div[data-testid="stMetric"] {
        background: rgba(22, 39, 61, .92);
        border: 1px solid rgba(148, 163, 184, .20);
        border-radius: 14px;
        padding: 15px;
    }
    div[data-testid="stMetric"] label {
        color: #a9bbcf !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }
    .stButton button, .stDownloadButton button {
        border-radius: 10px;
        font-weight: 700;
    }
    .result-normal {
        border-left: 5px solid #34d399;
        background: rgba(16, 65, 58, .55);
        border-radius: 12px;
        padding: 16px 18px;
    }
    .result-fog {
        border-left: 5px solid #fb7185;
        background: rgba(83, 34, 51, .55);
        border-radius: 12px;
        padding: 16px 18px;
    }
    .footer {
        color: #8195ad;
        font-size: 12px;
        text-align: center;
        padding: 24px 0 8px 0;
    }
    .stAlert {
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# LOAD EXISTING MODEL BUNDLE
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    bundle = joblib.load("gait_model_bundle.pkl")
    return bundle["model"], bundle["feature_names"]

try:
    model, feature_names = load_model()
except Exception as exc:
    st.error("Model file load nahi ho paayi. GitHub repository mein `gait_model_bundle.pkl` file check karein.")
    st.code(str(exc))
    st.stop()

# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🚶 FoG Detection")
    st.caption("Movement Analysis System")
    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["Home", "Upload & Predict", "About Project"],
        label_visibility="visible"
    )
    st.divider()
    st.markdown("**Project**")
    st.caption("Freezing of Gait Detection")
    st.caption("Python • Machine Learning • Streamlit")
    st.divider()
    st.caption("Educational project — not a medical diagnostic tool.")

# ---------------------------------------------------------
# HOME PAGE
# ---------------------------------------------------------
if page == "Home":
    st.markdown("""
    <div class="hero">
        <div class="eyebrow">Machine Learning Application</div>
        <h1>Freezing of Gait Detection</h1>
        <p>Parkinson's Disease Movement Pattern Analysis</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Welcome")
    st.write(
        "This application analyses extracted movement features from sensor data "
        "and predicts whether a movement window is Normal Movement or a possible "
        "Freezing of Gait (FoG) pattern."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="info-card">
            <div class="info-label">Input format</div>
            <div class="info-value">CSV</div>
            <div class="muted">Extracted movement features</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">Required features</div>
            <div class="info-value">{len(feature_names)}</div>
            <div class="muted">Model input columns</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="info-card">
            <div class="info-label">Output classes</div>
            <div class="info-value">2</div>
            <div class="muted">Normal / Freezing</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">How to use</div>', unsafe_allow_html=True)
    st.markdown("""
    1. Open **Upload & Predict** from the sidebar.
    2. Upload a CSV containing the extracted movement features.
    3. Review the prediction results and FoG probability.
    4. Download the results as a CSV file if needed.
    """)
    st.info(
        "Important: Upload the feature CSV generated by your project. "
        "This app does not currently accept raw sensor TXT files."
    )

# ---------------------------------------------------------
# UPLOAD AND PREDICTION PAGE
# ---------------------------------------------------------
elif page == "Upload & Predict":
    st.markdown("""
    <div class="hero">
        <div class="eyebrow">Prediction Workspace</div>
        <h1>Upload Movement Data</h1>
        <p>Upload the CSV containing the extracted sensor features.</p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Educational use only. This model does not diagnose Parkinson's disease "
        "or replace medical assessment."
    )

    uploaded_file = st.file_uploader(
        "Choose feature CSV file",
        type=["csv"],
        help=f"CSV must contain the {len(feature_names)} feature columns used during model training."
    )

    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)

            if data.empty:
                st.warning("Uploaded CSV is empty. Please select a CSV containing feature rows.")
                st.stop()

            missing = [col for col in feature_names if col not in data.columns]

            if missing:
                st.error("Required feature columns are missing from this CSV.")
                st.write("Missing columns:")
                st.code(", ".join(missing))
                st.stop()

            # Keep exactly the feature order used by the trained model.
            X = data.loc[:, feature_names].apply(pd.to_numeric, errors="coerce")

            if X.isna().any().any():
                st.error("Some required feature values are blank or non-numeric. Please clean the CSV and upload again.")
                st.stop()

            probabilities = model.predict_proba(X)

            if 2 not in list(model.classes_):
                st.error("The loaded model does not contain class 2, so FoG probability cannot be calculated.")
                st.stop()

            fog_class_index = list(model.classes_).index(2)
            fog_probability = probabilities[:, fog_class_index]

            results = data.copy()
            results["FoG Probability"] = fog_probability
            results["Prediction"] = [
                "Freezing Movement" if probability >= 0.20 else "Normal Movement"
                for probability in fog_probability
            ]

            total_rows = len(results)
            fog_count = int((results["Prediction"] == "Freezing Movement").sum())
            normal_count = total_rows - fog_count
            fog_percent = (fog_count / total_rows) * 100 if total_rows else 0

            st.success("Prediction completed successfully!")

            st.markdown('<div class="section-title">Prediction Overview</div>', unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Windows", f"{total_rows:,}")
            m2.metric("Normal Movement", f"{normal_count:,}")
            m3.metric("Freezing Movement", f"{fog_count:,}")
            m4.metric("FoG Windows", f"{fog_percent:.1f}%")

            st.markdown('<div class="section-title">Prediction Summary</div>', unsafe_allow_html=True)
            chart_col, detail_col = st.columns([1.15, 1])

            with chart_col:
                summary = results["Prediction"].value_counts().reindex(
                    ["Normal Movement", "Freezing Movement"], fill_value=0
                )
                st.bar_chart(summary, color="#38bdf8")

            with detail_col:
                st.markdown("#### Result interpretation")
                st.markdown(
                    f'<div class="result-normal"><b>Normal Movement</b><br>'
                    f'<span style="font-size:26px;font-weight:800">{normal_count:,}</span>'
                    f'<br><span class="muted">Predicted windows</span></div>',
                    unsafe_allow_html=True
                )
                st.write("")
                st.markdown(
                    f'<div class="result-fog"><b>Freezing Movement</b><br>'
                    f'<span style="font-size:26px;font-weight:800">{fog_count:,}</span>'
                    f'<br><span class="muted">Predicted windows</span></div>',
                    unsafe_allow_html=True
                )

            st.markdown('<div class="section-title">Detailed Predictions</div>', unsafe_allow_html=True)
            st.dataframe(results, use_container_width=True, hide_index=True)

            csv_data = results.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇ Download Prediction Results",
                data=csv_data,
                file_name="gait_predictions.csv",
                mime="text/csv",
                use_container_width=False
            )

        except Exception as exc:
            st.error("CSV process karte waqt error aaya. File format aur feature values check karein.")
            st.code(str(exc))
    else:
        st.markdown("""
        <div class="info-card">
            <div class="info-label">Waiting for dataset</div>
            <div class="info-value">📂 Upload a CSV</div>
            <div class="muted">Your prediction summary and results will appear here after upload.</div>
        </div>
        """, unsafe_allow_html=True)

# ---------------------------------------------------------
# ABOUT PAGE
# ---------------------------------------------------------
else:
    st.markdown("""
    <div class="hero">
        <div class="eyebrow">Project Information</div>
        <h1>About This Project</h1>
        <p>Freezing of Gait Detection using Python and Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project objective")
    st.write(
        "The project uses movement features extracted from wearable-sensor recordings "
        "to classify movement windows as Normal Movement or Freezing of Gait patterns."
    )

    st.markdown("### Model input")
    st.write(f"The trained model expects {len(feature_names)} feature columns.")
    with st.expander("View required feature names"):
        st.write(feature_names)

    st.markdown("### Important limitation")
    st.warning(
        "This is an educational machine-learning project. A predicted Freezing Movement "
        "is a model output based on the uploaded features, not a medical diagnosis."
    )

st.markdown(
    '<div class="footer">Freezing of Gait Detection • Academic Project • Built with Streamlit</div>',
    unsafe_allow_html=True
)
