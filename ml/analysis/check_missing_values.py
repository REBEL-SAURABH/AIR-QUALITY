
import pandas as pd

file_path = "dataset/raw/AP001.csv"

df = pd.read_csv(file_path, low_memory=False)

print("=" * 55)
print("       AIRGUARD - MISSING VALUES ANALYSIS")
print("=" * 55)

print("\nTotal Rows:", len(df))
print("Total Columns:", len(df.columns))

print("\nMissing Values in Each Column:")
print(df.isnull().sum().to_string())

print("\nMissing Percentage:")
missing_percent = (df.isnull().mean() * 100).round(2)
print(missing_percent.to_string())

print("\nCompletely Empty Rows:", df.isnull().all(axis=1).sum())

print("\nPM2.5 Statistics:")
print(df["PM2.5 (ug/m3)"].describe())

print("\nPM2.5 Available Records:",
      df["PM2.5 (ug/m3)"].notnull().sum())

print("\nPM2.5 Missing Records:",
      df["PM2.5 (ug/m3)"].isnull().sum())
