
import pandas as pd

file_path = "dataset/raw/AP001.csv"

df = pd.read_csv(file_path, low_memory=False)

# Convert date columns
df["From Date"] = pd.to_datetime(
    df["From Date"], errors="coerce"
)

df["To Date"] = pd.to_datetime(
    df["To Date"], errors="coerce"
)

# Sort data by time
df = df.sort_values("From Date")

print("=" * 55)
print("       AIRGUARD - DATA QUALITY CHECK")
print("=" * 55)

print("\nDate Range:")
print("Start:", df["From Date"].min())
print("End:", df["From Date"].max())

print("\nDuplicate From Date:",
      df["From Date"].duplicated().sum())

print("\nInvalid Dates:",
      df["From Date"].isna().sum())

pm25 = df["PM2.5 (ug/m3)"]

print("\nNegative PM2.5 Values:",
      (pm25 < 0).sum())

print("\nZero PM2.5 Values:",
      (pm25 == 0).sum())

print("\nPM2.5 Values Above 500:",
      (pm25 > 500).sum())

# Check time gaps between consecutive records
time_diff = df["From Date"].diff()

print("\nTime Difference Distribution:")
print(time_diff.value_counts().head(10))

print("\nData Quality Check Completed!")
