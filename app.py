import streamlit as st
import pandas as pd
import io
import os

from core.ingestion import DataIngestion
from core.profiling import DataProfiler
from core.cleaner import AutoDataCleaner

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Automated Data Quality Pipeline",
    page_icon="🧹",
    layout="wide"
)

st.title("🧹 Automated Data Quality & Imputation Pipeline")

# -----------------------------
# SESSION STATE
# -----------------------------
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None

if "clean_df" not in st.session_state:
    st.session_state.clean_df = None

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

# -----------------------------
# SIDEBAR CONFIGURATION
# -----------------------------
st.sidebar.header("⚙ Configuration")

knn_neighbors = st.sidebar.slider("KNN Neighbors", 1, 15, 5)

cat_strategy = st.sidebar.selectbox(
    "Categorical Imputation Strategy",
    ["most_frequent", "constant"]
)

contamination = st.sidebar.slider(
    "Outlier Contamination Rate",
    0.01, 0.3, 0.05
)

outlier_strategy = st.sidebar.selectbox(
    "Outlier Strategy",
    ["remove", "cap", "flag"]
)

scaling_strategy = st.sidebar.selectbox(
    "Scaling Strategy",
    ["auto", "standard", "minmax"]
)

st.sidebar.markdown("---")

# -----------------------------
# FILE UPLOAD
# -----------------------------
st.header("📂 Upload Dataset")

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file:

    try:
        df = DataIngestion.load_csv(uploaded_file)
        st.session_state.raw_df = df

        st.success("Dataset loaded successfully!")

    except Exception as e:
        st.error(f"Error loading file: {e}")

# -----------------------------
# DATA PREVIEW
# -----------------------------
if st.session_state.raw_df is not None:

    df = st.session_state.raw_df

    st.subheader("🔍 Dataset Preview")
    st.dataframe(df.head())

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Rows", df.shape[0])
    with col2:
        st.metric("Columns", df.shape[1])

# -----------------------------
# DATA PROFILING
# -----------------------------
if st.session_state.raw_df is not None:

    st.header("📊 Data Profiling")

    profiler = DataProfiler()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Missing Value Percentage")
        st.dataframe(profiler.missing_percentage(df))

    with col2:
        st.subheader("Summary Statistics")
        st.dataframe(profiler.summary_statistics(df))

    st.subheader("Correlation Heatmap")
    heatmap = profiler.plot_correlation_heatmap(df)
    if heatmap:
        st.pyplot(heatmap)

    # Distribution selector
    st.subheader("Distribution Plot")
    selected_col = st.selectbox("Select column", df.columns)

    try:
        dist_plot = profiler.plot_distribution(df, selected_col)
        st.pyplot(dist_plot)
    except:
        st.warning("Cannot plot this column.")

# -----------------------------
# PREPROCESSING
# -----------------------------
if st.session_state.raw_df is not None:

    st.header("🚀 Run Automated Cleaning")

    if st.button("Start Cleaning"):

        with st.spinner("Processing dataset..."):

            try:
                cleaner = AutoDataCleaner(
                    knn_neighbors=knn_neighbors,
                    cat_strategy=cat_strategy,
                    contamination=contamination,
                    outlier_strategy=outlier_strategy,
                    scaling_strategy=scaling_strategy
                )

                clean_df = cleaner.fit_transform(df)

                st.session_state.clean_df = clean_df
                st.session_state.pipeline = cleaner

                st.success("Cleaning completed successfully!")

            except Exception as e:
                st.error(f"Processing failed: {e}")

# -----------------------------
# RESULTS
# -----------------------------
if st.session_state.clean_df is not None:

    st.header("✅ Cleaned Dataset")

    clean_df = st.session_state.clean_df

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Before")
        st.dataframe(st.session_state.raw_df.head())

    with col2:
        st.subheader("After")
        st.dataframe(clean_df.head())

    # Download Clean CSV
    csv_buffer = io.StringIO()
    clean_df.to_csv(csv_buffer, index=False)

    st.download_button(
        label="⬇ Download Cleaned CSV",
        data=csv_buffer.getvalue(),
        file_name="cleaned_dataset.csv",
        mime="text/csv"
    )

    # Save pipeline temporarily
    if not os.path.exists("artifacts"):
        os.makedirs("artifacts")

    pipeline_path = "artifacts/cleaning_pipeline.joblib"
    st.session_state.pipeline.save_pipeline(pipeline_path)

    with open(pipeline_path, "rb") as f:
        st.download_button(
            label="⬇ Download Preprocessing Pipeline",
            data=f,
            file_name="cleaning_pipeline.joblib",
            mime="application/octet-stream"
        )

st.markdown("---")
st.markdown("Built with ❤️ using Streamlit & Scikit-Learn")