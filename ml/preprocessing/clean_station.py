
import os
import pandas as pd

INPUT_FILE = "dataset/raw/AP001.csv"
OUTPUT_DIR = "dataset/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE, low_memory=False)

# 1. Convert dates
df["From Date"] = pd.to_datetime(
    df["From Date"], errors="coerce"
)

df["To Date"] = pd.to_datetime(
    df["To Date"], errors="coerce"
)

# 2. Remove invalid dates and sort
df = df.dropna(subset=["From Date"])
df = df.sort_values("From Date")

# 3. Remove duplicate timestamps
df = df.drop_duplicates(subset=["From Date"])

# 4. Remove completely empty columns
df = df.dropna(axis=1, how="all")

# 5. Remove BP because of excessive missing values
if "BP (mmHg)" in df.columns:
    df = df.drop(columns=["BP (mmHg)"])

# 6. Remove rows where prediction target is missing
target = "PM2.5 (ug/m3)"
df = df.dropna(subset=[target])

# 7. Interpolate other numeric features
numeric_cols = df.select_dtypes(
    include="number"
).columns.tolist()

feature_cols = [
    col for col in numeric_cols if col != target
]

df = df.set_index("From Date")

df[feature_cols] = df[feature_cols].interpolate(
    method="time",
    limit=3,
    limit_area="inside"
)

df = df.reset_index()

# 8. Save processed data
output_file = os.path.join(
    OUTPUT_DIR, "AP001_cleaned.csv"
)

df.to_csv(output_file, index=False)

print("=" * 50)
print("AIRGUARD - PREPROCESSING COMPLETED")
print("=" * 50)

print("Original rows: 59150")
print("Cleaned rows:", len(df))
print("Remaining columns:", len(df.columns))
print("Remaining missing values:")
print(df.isnull().sum().to_string())

print("\nSaved:", output_file)
