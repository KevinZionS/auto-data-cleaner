import pandas as pd
from sklearn.preprocessing import OneHotEncoder

class EncodingHandler:

    def __init__(self):
        self.encoder = None
        self.encoded_columns = None

    def fit(self, df, cat_cols):

        if not cat_cols:
            return

        self.encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        self.encoder.fit(df[cat_cols])
        self.encoded_columns = self.encoder.get_feature_names_out(cat_cols)

    def transform(self, df, cat_cols):

        if not cat_cols or not self.encoder:
            return df

        df_copy = df.copy()

        encoded_array = self.encoder.transform(df_copy[cat_cols])
        encoded_df = pd.DataFrame(
            encoded_array,
            columns=self.encoded_columns,
            index=df_copy.index
        )

        df_copy = df_copy.drop(columns=cat_cols)
        df_copy = pd.concat([df_copy, encoded_df], axis=1)

        return df_copy