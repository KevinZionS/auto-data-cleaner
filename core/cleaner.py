import joblib
import pandas as pd
import logging
from typing import Tuple, List

from .utils import detect_column_types, setup_logger
from .missing_handler import MissingValueHandler
from .outlier_handler import OutlierHandler
from .encoding import EncodingHandler
from .scaling import ScalingHandler


class AutoDataCleaner:
    """
    Production-grade automated data cleaning pipeline.
    Compatible with ML workflows and serialization.
    """

    def __init__(
        self,
        knn_neighbors: int = 5,
        cat_strategy: str = "most_frequent",
        contamination: float = 0.05,
        outlier_strategy: str = "remove",
        scaling_strategy: str = "auto",
    ):

        self.logger = setup_logger()

        self.knn_neighbors = knn_neighbors
        self.cat_strategy = cat_strategy
        self.contamination = contamination
        self.outlier_strategy = outlier_strategy
        self.scaling_strategy = scaling_strategy

        self.num_cols: List[str] = []
        self.cat_cols: List[str] = []
        self.fitted = False

        self.missing_handler = MissingValueHandler(
            n_neighbors=self.knn_neighbors,
            cat_strategy=self.cat_strategy,
        )

        self.outlier_handler = OutlierHandler(
            contamination=self.contamination,
            strategy=self.outlier_strategy,
        )

        self.encoder = EncodingHandler()
        self.scaler = ScalingHandler(strategy=self.scaling_strategy)

    # -------------------------
    # Internal Validation
    # -------------------------
    def _validate_input(self, df: pd.DataFrame):
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame.")
        if df.empty:
            raise ValueError("Input DataFrame is empty.")

    # -------------------------
    # FIT
    # -------------------------
    def fit(self, df: pd.DataFrame):

        self._validate_input(df)
        self.logger.info("Starting fit process.")

        self.num_cols, self.cat_cols = detect_column_types(df)

        self.logger.info(f"Numerical columns: {self.num_cols}")
        self.logger.info(f"Categorical columns: {self.cat_cols}")

        # Missing handling
        self.missing_handler.fit(df, self.num_cols, self.cat_cols)
        df = self.missing_handler.transform(df, self.num_cols, self.cat_cols)

        # Outliers
        self.outlier_handler.fit(df, self.num_cols)
        df = self.outlier_handler.transform(df, self.num_cols)

        # Encoding
        self.encoder.fit(df, self.cat_cols)
        df = self.encoder.transform(df, self.cat_cols)

        # Scaling
        self.scaler.fit(df, self.num_cols)

        self.fitted = True
        self.logger.info("Fit completed successfully.")

        return self

    # -------------------------
    # TRANSFORM
    # -------------------------
    def transform(self, df: pd.DataFrame):

        if not self.fitted:
            raise RuntimeError("Pipeline must be fitted before calling transform.")

        self._validate_input(df)

        df = self.missing_handler.transform(df, self.num_cols, self.cat_cols)
        df = self.outlier_handler.transform(df, self.num_cols)
        df = self.encoder.transform(df, self.cat_cols)
        df = self.scaler.transform(df, self.num_cols)

        return df

    # -------------------------
    # FIT_TRANSFORM
    # -------------------------
    def fit_transform(self, df: pd.DataFrame):
        return self.fit(df).transform(df)

    # -------------------------
    # SAVE / LOAD
    # -------------------------
    def save_pipeline(self, path: str):
        joblib.dump(self, path)
        self.logger.info(f"Pipeline saved to {path}")

    @staticmethod
    def load_pipeline(path: str):
        return joblib.load(path)