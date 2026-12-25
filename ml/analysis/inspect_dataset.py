
import os
import pandas as pd

DATASET_PATH = "dataset/raw"

print("=" * 60)
print("       AIRGUARD - DATASET INSPECTION")
print("=" * 60)

csv_files = []

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.lower().endswith(".csv"):
            csv_files.append(os.path.join(root, file))

print("\nTotal CSV files:", len(csv_files))

if not csv_files:
    print("No CSV files found! Check dataset folder.")
    exit()

print("\nFirst 10 CSV files:")

for file in csv_files[:10]:
    print(os.path.basename(file))

# Inspect only one CSV initially
sample_file = csv_files[0]

print("\nInspecting:", os.path.basename(sample_file))

df = pd.read_csv(
    sample_file,
    nrows=5,
    low_memory=False
)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 records:")
print(df.to_string(index=False))

print("\nDataset inspection completed!")
