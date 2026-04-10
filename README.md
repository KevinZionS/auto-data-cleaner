# Automated Data Quality & Imputation Pipeline

A production-ready automated preprocessing system that:

- Handles missing values (KNN Imputation)
- Detects outliers (Isolation Forest)
- Performs feature scaling
- Encodes categorical features
- Exports reusable ML preprocessing pipelines

## Tech Stack

Python, Scikit-learn, Streamlit, Docker

## Run Locally

pip install -r requirements.txt
streamlit run app.py

## Docker

docker build -t auto-cleaner .
docker run -p 8501:8501 auto-cleaner

## Features

- Interactive profiling
- Configurable preprocessing
- Export cleaned dataset
- Export pipeline (.joblib)
- Deployment ready

## License

MIT