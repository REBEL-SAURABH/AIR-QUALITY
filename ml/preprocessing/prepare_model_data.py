
import os
import pandas as pd

INPUT_FILE = "dataset/processed/india_air_quality.csv"
OUTPUT_DIR = "dataset/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Only common, consistently named features
selected_columns = [
    "From Date",
    "Station",
    "PM2.5 (ug/m3)",
    "PM10 (ug/m3)",
    "NO (ug/m3)",
    "NO2 (ug/m3)",
    "NOx (ppb)",
    "NH3 (ug/m3)",
    "SO2 (ug/m3)",
    "CO (mg/m3)",
    "Ozone (ug/m3)",
    "Temp (degree C)",
    "RH (%)",
    "WS (m/s)",
    "WD (deg)",
    "SR (W/mt2)",
    "VWS (m/s)",
    "RF (mm)",
    "AT (degree C)"
]

# Read only required columns, in chunks
chunks = []

for chunk in pd.read_csv(
    INPUT_FILE,
    usecols=lambda col: col in selected_columns,
    chunksize=100000,
    low_memory=False
):
    # Ensure expected columns exist
    for col in selected_columns:
        if col not in chunk.columns:
            chunk[col] = pd.NA

    chunk = chunk[selected_columns]

    # Parse date
    chunk["From Date"] = pd.to_datetime(
        chunk["From Date"], errors="coerce"
    )

    # Keep valid target and station
    chunk = chunk.dropna(
        subset=["From Date", "Station", "PM2.5 (ug/m3)"]
    )

    chunks.append(chunk)

    print("Processed rows:", sum(len(x) for x in chunks))

# Combine selected columns
data = pd.concat(chunks, ignore_index=True)

data = data.sort_values(["Station", "From Date"])

output_file = os.path.join(
    OUTPUT_DIR, "india_model_data.csv"
)

data.to_csv(output_file, index=False)

print("\nMODEL DATA PREPARATION COMPLETED")
print("Records:", len(data))
print("Stations:", data["Station"].nunique())
print("Features:", len(data.columns))
print("Saved:", output_file)
