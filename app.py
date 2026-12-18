import io
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from auditor import (
    audit_dataframe, clean_dataframe, detect_anomalies,
    train_and_evaluate, make_download
)

st.set_page_config(page_title="Smart Data Auditor Pro", page_icon="🔎", layout="wide")
st.title("🔎 Smart Data Auditor Pro")
st.caption("A practical data-quality, cleaning, anomaly-detection and machine-learning workbench.")

with st.sidebar:
    st.header("1. Upload data")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    st.divider()
    st.caption("Demo dataset")
    demo = st.button("Load sample dataset", use_container_width=True)

if demo:
    sample_path = Path(__file__).parent / "data" / "sample_customer_churn.csv"
    df = pd.read_csv(sample_path)
    st.session_state["dataset"] = df
    st.session_state["filename"] = "sample_customer_churn.csv"

if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        st.session_state["dataset"] = df
        st.session_state["filename"] = uploaded.name
    except Exception as e:
        st.error(f"Could not read this CSV: {e}")

if "dataset" not in st.session_state:
    st.info("Upload a CSV file or select **Load sample dataset** in the sidebar to begin.")
    st.markdown("""
    **Workflow**
    1. Profile data quality and explore the dataset.
    2. Clean missing values and duplicates.
    3. Detect unusual rows using Isolation Forest or Local Outlier Factor.
    4. Optionally train a supervised model and review evaluation metrics.
    5. Download the cleaned data and anomaly report.
    """)
    st.stop()

df = st.session_state["dataset"].copy()
st.subheader(f"Dataset: {st.session_state.get('filename', 'uploaded data')}")
c1,c2,c3,c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", f"{df.shape[1]:,}")
c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Data audit & EDA", "🧹 Data cleaning", "🚨 Anomaly detection", "🤖 ML model"])

with tab1:
    st.markdown("### Preview")
    st.dataframe(df.head(100), use_container_width=True)
    st.markdown("### Data types and quality profile")
    profile = audit_dataframe(df)
    st.dataframe(profile, use_container_width=True)
    st.markdown("### Numeric summary")
    numeric = df.select_dtypes(include=np.number)
    if not numeric.empty:
        st.dataframe(numeric.describe().T, use_container_width=True)
        col = st.selectbox("Choose a numeric column to visualize", numeric.columns)
        fig, ax = plt.subplots()
        ax.hist(numeric[col].dropna(), bins=25)
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(col); ax.set_ylabel("Frequency")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No numeric columns available for a numeric distribution chart.")

with tab2:
    st.markdown("### Cleaning options")
    method = st.selectbox("Numeric missing-value strategy", ["median", "mean", "most_frequent", "knn", "iterative"])
    cat_method = st.selectbox("Categorical missing-value strategy", ["most_frequent", "constant"])
    constant = st.text_input("Replacement text for categorical constant strategy", "Unknown")
    drop_duplicates = st.checkbox("Remove duplicate rows", value=True)
    if st.button("Run cleaning", type="primary"):
        try:
            cleaned, cleaning_log = clean_dataframe(
                df, numeric_strategy=method, categorical_strategy=cat_method,
                categorical_constant=constant, drop_duplicates=drop_duplicates
            )
            st.session_state["cleaned"] = cleaned
            st.session_state["cleaning_log"] = cleaning_log
            st.success("Cleaning completed.")
        except Exception as e:
            st.error(f"Cleaning failed: {e}")
    if "cleaned" in st.session_state:
        st.markdown("### Cleaning report")
        st.json(st.session_state.get("cleaning_log", {}))
        st.dataframe(st.session_state["cleaned"].head(100), use_container_width=True)
        st.download_button("Download cleaned CSV",
            make_download(st.session_state["cleaned"]), "cleaned_data.csv", "text/csv")

with tab3:
    st.markdown("### ML-based anomaly detection")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if len(numeric_cols) < 1:
        st.warning("Anomaly detection requires at least one numeric column.")
    else:
        features = st.multiselect("Numeric features", numeric_cols, default=numeric_cols)
        algorithm = st.selectbox("Algorithm", ["Isolation Forest", "Local Outlier Factor"])
        contamination = st.slider("Expected proportion of anomalies", 0.01, 0.30, 0.05, 0.01)
        if st.button("Detect anomalies"):
            try:
                report = detect_anomalies(df, features, algorithm, contamination)
                st.session_state["anomaly_report"] = report
                st.success(f"Flagged {int(report['is_anomaly'].sum())} anomalous rows.")
            except Exception as e:
                st.error(f"Detection failed: {e}")
        if "anomaly_report" in st.session_state:
            report = st.session_state["anomaly_report"]
            st.dataframe(report.head(100), use_container_width=True)
            st.download_button("Download anomaly report",
                make_download(report), "anomaly_report.csv", "text/csv")
            st.caption("Anomaly flags are model estimates, not proof that a record is wrong.")

with tab4:
    st.markdown("### Supervised machine-learning workflow")
    st.caption("Select a target column that contains the outcome you want to predict.")
    target = st.selectbox("Target column", ["— Select target —"] + list(df.columns))
    if target != "— Select target —":
        task = st.selectbox("Problem type", ["Auto-detect", "Classification", "Regression"])
        test_size = st.slider("Test set size", 0.10, 0.40, 0.20, 0.05)
        if st.button("Train baseline models", type="primary"):
            try:
                result = train_and_evaluate(df, target, task, test_size)
                st.session_state["model_result"] = result
                st.success("Training and evaluation completed.")
            except Exception as e:
                st.error(f"Model training failed: {e}")
        if "model_result" in st.session_state:
            result = st.session_state["model_result"]
            st.write(f"**Detected task:** {result['task']}")
            st.write(f"**Best baseline model:** {result['best_model']}")
            st.json(result["metrics"])
            st.dataframe(result["comparison"], use_container_width=True)
            if result.get("confusion_matrix") is not None:
                st.markdown("#### Confusion matrix")
                st.dataframe(pd.DataFrame(result["confusion_matrix"]))
            st.info("This is a baseline experiment. Validate assumptions, avoid data leakage, and tune models before production use.")

st.divider()
st.caption("Smart Data Auditor Pro • Educational portfolio project • Python + pandas + scikit-learn + Streamlit")
