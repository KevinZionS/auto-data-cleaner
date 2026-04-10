import pandas as pd
from .utils import detect_column_types

class DataIngestion:

    @staticmethod
    def load_csv(file):
        df = pd.read_csv(file)
        return df

    @staticmethod
    def summarize(df):
        summary = {
            "shape": df.shape,
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict()
        }
        return summary

    @staticmethod
    def infer_types(df):
        return detect_column_types(df)