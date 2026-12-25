
import pandas as pd

file_path = "dataset/processed/india_air_quality.csv"

print("AIRGUARD - COMBINED DATASET")

df = pd.read_csv(
    file_path,
    nrows=5,
    low_memory=False
)

print("\nColumns:")
print(df.columns.tolist())

print("\nSample records:")
print(df.to_string(index=False))

print("\nData types:")
print(df.dtypes.to_string())

print("\nDataset inspection completed!")

