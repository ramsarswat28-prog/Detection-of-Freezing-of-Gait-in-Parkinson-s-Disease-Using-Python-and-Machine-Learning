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
