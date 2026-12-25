
import pandas as pd
import os

INPUT_FILE = "dataset/processed/india_features.csv"
OUTPUT_DIR = "dataset/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading dataset...")

data = pd.read_csv(INPUT_FILE)

data["From Date"] = pd.to_datetime(data["From Date"])

data = data.sort_values(["Station", "From Date"])

print("Splitting dataset station-wise...")

train_parts = []
test_parts = []

for station, group in data.groupby("Station", sort=False):

    split_index = int(len(group) * 0.8)

    train_parts.append(group.iloc[:split_index])
    test_parts.append(group.iloc[split_index:])

train_data = pd.concat(train_parts, ignore_index=True)
test_data = pd.concat(test_parts, ignore_index=True)

train_data.to_csv(
    os.path.join(OUTPUT_DIR, "train_data.csv"), index=False
)

test_data.to_csv(
    os.path.join(OUTPUT_DIR, "test_data.csv"), index=False
)

print("\nDATASET SPLITTING COMPLETED")
print("Training records:", len(train_data))
print("Testing records:", len(test_data))
print("Training stations:", train_data["Station"].nunique())
print("Testing stations:", test_data["Station"].nunique())
