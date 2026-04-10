import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

class DataProfiler:

    @staticmethod
    def missing_percentage(df):
        return (df.isnull().sum() / len(df)) * 100

    @staticmethod
    def summary_statistics(df):
        return df.describe(include="all")

    @staticmethod
    def correlation_matrix(df):
        numeric_df = df.select_dtypes(include="number")
        if numeric_df.shape[1] > 1:
            return numeric_df.corr()
        return None

    @staticmethod
    def plot_distribution(df, column):
        plt.figure(figsize=(6,4))
        sns.histplot(df[column].dropna(), kde=True)
        plt.title(f"Distribution of {column}")
        plt.tight_layout()
        return plt

    @staticmethod
    def plot_correlation_heatmap(df):
        corr = DataProfiler.correlation_matrix(df)
        if corr is not None:
            plt.figure(figsize=(8,6))
            sns.heatmap(corr, annot=False, cmap="coolwarm")
            plt.title("Correlation Matrix")
            plt.tight_layout()
            return plt
        return None     