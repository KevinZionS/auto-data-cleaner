import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from scipy.stats import skew

class ScalingHandler:

    def __init__(self, strategy="auto"):
        self.strategy = strategy
        self.scaler = None

    def fit(self, df, num_cols):

        if not num_cols:
            return

        if self.strategy == "auto":
            skewness = df[num_cols].apply(skew).mean()
            if abs(skewness) < 1:
                self.scaler = StandardScaler()
            else:
                self.scaler = MinMaxScaler()
        elif self.strategy == "standard":
            self.scaler = StandardScaler()
        else:
            self.scaler = MinMaxScaler()

        self.scaler.fit(df[num_cols])

    def transform(self, df, num_cols):

        if not num_cols or not self.scaler:
            return df

        df_copy = df.copy()
        df_copy[num_cols] = self.scaler.transform(df_copy[num_cols])
        return df_copy