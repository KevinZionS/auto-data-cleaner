import pandas as pd
from core.cleaner import AutoDataCleaner

df = pd.read_csv("sample_data/messy_dataset.csv")

cleaner = AutoDataCleaner(
    knn_neighbors=3,
    contamination=0.1,
    outlier_strategy="flag"
)

clean_df = cleaner.fit_transform(df)

print("Original Shape:", df.shape)
print("Cleaned Shape:", clean_df.shape)
print(clean_df.head())


