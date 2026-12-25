
import pandas as pd

file_path = "dataset/processed/AP001_cleaned.csv"

df = pd.read_csv(file_path, low_memory=False)

target = "PM2.5 (ug/m3)"

print("=" * 55)
print("       AIRGUARD - CLEANED DATA VALIDATION")
print("=" * 55)

print("\nShape:", df.shape)

print("\nPM2.5 missing:", df[target].isna().sum())

print("\nDuplicate timestamps:",
      df["From Date"].duplicated().sum())

print("\nRemaining missing values:",
      df.isnull().sum().sum())

print("\nPM2.5 Statistics:")
print(df[target].describe())

print("\nFirst 5 records:")
print(df.head().to_string(index=False))

print("\nValidation completed!")
