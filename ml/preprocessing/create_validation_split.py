
import os
import pandas as pd

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

TRAIN_FILE = os.path.join(
    BASE_DIR, "dataset", "processed", "train_data.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "dataset", "processed"
)

TRAIN_OUTPUT = os.path.join(
    OUTPUT_DIR, "model_train_data.csv"
)

VAL_OUTPUT = os.path.join(
    OUTPUT_DIR, "validation_data.csv"
)

CHUNK_SIZE = 100000

print("\nAIRGUARD - VALIDATION DATA SPLITTING")

# Read existing training data
df = pd.read_csv(TRAIN_FILE, low_memory=False)

print("Original training records:", len(df))

# Required columns
df["From Date"] = pd.to_datetime(
    df["From Date"], errors="coerce"
)

df = df.dropna(
    subset=["Station", "From Date", "PM2.5 (ug/m3)"]
)

# Sort each station chronologically
df = df.sort_values(
    ["Station", "From Date"]
).reset_index(drop=True)

# Station-wise chronological 80:20 split
train_parts = []
val_parts = []

for station, group in df.groupby("Station", sort=False):

    split_index = int(len(group) * 0.80)

    if split_index == 0 or split_index == len(group):
        continue

    train_parts.append(group.iloc[:split_index])
    val_parts.append(group.iloc[split_index:])

model_train = pd.concat(
    train_parts, ignore_index=True
)

validation = pd.concat(
    val_parts, ignore_index=True
)

# Save files
model_train.to_csv(TRAIN_OUTPUT, index=False)
validation.to_csv(VAL_OUTPUT, index=False)

print("\n========== SPLIT SUMMARY ==========")
print("Model training records:", len(model_train))
print("Validation records:", len(validation))
print("Training stations:", model_train["Station"].nunique())
print("Validation stations:", validation["Station"].nunique())
print("===================================")

print("\nSaved:", TRAIN_OUTPUT)
print("Saved:", VAL_OUTPUT)
print("\nValidation split completed!")
