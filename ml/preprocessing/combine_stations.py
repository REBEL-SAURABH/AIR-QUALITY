
import os
import glob
import pandas as pd

INPUT_DIR = "dataset/processed"
OUTPUT_DIR = "dataset/processed"

files = glob.glob(
    os.path.join(INPUT_DIR, "*_cleaned.csv")
)

all_data = []

for i, file in enumerate(files, start=1):
    try:
        df = pd.read_csv(file, low_memory=False)

        if "Station" not in df.columns:
            df["Station"] = os.path.basename(file).replace(
                "_cleaned.csv", ""
            )

        all_data.append(df)

        print(f"[{i}/{len(files)}] Loaded: {os.path.basename(file)}")

    except Exception as e:
        print("Error:", file, e)

combined = pd.concat(all_data, ignore_index=True)

combined["From Date"] = pd.to_datetime(
    combined["From Date"], errors="coerce"
)

combined = combined.dropna(subset=["From Date"])

combined = combined.sort_values(
    ["Station", "From Date"]
)

output_file = os.path.join(
    OUTPUT_DIR, "india_air_quality.csv"
)

combined.to_csv(output_file, index=False)

print("\n====================================")
print("INDIA DATASET CREATED")
print("====================================")
print("Total stations:", combined["Station"].nunique())
print("Total records:", len(combined))
print("Total columns:", len(combined.columns))
print("Saved:", output_file)
