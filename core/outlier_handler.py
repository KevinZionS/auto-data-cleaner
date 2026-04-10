import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

class OutlierHandler:

    def __init__(self, contamination=0.05, strategy="remove"):
        self.contamination = contamination
        self.strategy = strategy
        self.model = None
        self.outlier_mask = None

    def fit(self, df, num_cols):

        if not num_cols:
            return

        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=42
        )

        self.model.fit(df[num_cols])

    def transform(self, df, num_cols):

        if not num_cols or not self.model:
            return df

        df_copy = df.copy()

        preds = self.model.predict(df_copy[num_cols])
        self.outlier_mask = preds == -1

        if self.strategy == "remove":
            df_copy = df_copy[~self.outlier_mask]

        elif self.strategy == "cap":
            for col in num_cols:
                lower = df_copy[col].quantile(0.01)
                upper = df_copy[col].quantile(0.99)
                df_copy[col] = np.clip(df_copy[col], lower, upper)

        elif self.strategy == "flag":
            df_copy["is_outlier"] = self.outlier_mask.astype(int)

        return df_copy