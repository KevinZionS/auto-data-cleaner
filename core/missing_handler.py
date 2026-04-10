import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer

class MissingValueHandler:

    def __init__(self, n_neighbors=5, cat_strategy="most_frequent"):
        self.n_neighbors = n_neighbors
        self.cat_strategy = cat_strategy
        self.num_imputer = None
        self.cat_imputer = None

    def fit(self, df, num_cols, cat_cols):

        if num_cols:
            self.num_imputer = KNNImputer(n_neighbors=self.n_neighbors)
            self.num_imputer.fit(df[num_cols])

        if cat_cols:
            self.cat_imputer = SimpleImputer(strategy=self.cat_strategy)
            self.cat_imputer.fit(df[cat_cols])

    def transform(self, df, num_cols, cat_cols):

        df_copy = df.copy()

        if num_cols and self.num_imputer:
            df_copy[num_cols] = self.num_imputer.transform(df_copy[num_cols])

        if cat_cols and self.cat_imputer:
            df_copy[cat_cols] = self.cat_imputer.transform(df_copy[cat_cols])

        return df_copy