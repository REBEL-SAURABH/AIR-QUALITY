
import os
import pandas as pd

INPUT_DIR = "dataset/raw"
OUTPUT_DIR = "dataset/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

csv_files = [
    f for f in os.listdir(INPUT_DIR)
    if f.lower().endswith(".csv") and f != "stations_info.csv"  # the station list
]

successful = 0
failed = []

print("=" * 55)
print(" AIRGUARD - ALL STATIONS PREPROCESSING")
print("=" * 55)

for index, filename in enumerate(csv_files, start=1):

    try:
        file_path = os.path.join(INPUT_DIR, filename)

        df = pd.read_csv(file_path, low_memory=False)

        df["From Date"] = pd.to_datetime(
            df["From Date"], errors="coerce"
        )

        df["To Date"] = pd.to_datetime(
            df["To Date"], errors="coerce"
        )

        df = df.dropna(subset=["From Date"])
        df = df.sort_values("From Date")

        df = df.drop_duplicates(subset=["From Date"])
        df = df.dropna(axis=1, how="all")

        if "BP (mmHg)" in df.columns:
            df = df.drop(columns=["BP (mmHg)"])

        target = "PM2.5 (ug/m3)"

        if target not in df.columns:
            failed.append((filename, "PM2.5 column missing"))
            continue

        df = df.dropna(subset=[target])

        station_name = os.path.splitext(filename)[0]
        df["Station"] = station_name

        output_file = os.path.join(
            OUTPUT_DIR,
            station_name + "_cleaned.csv"
        )

        df.to_csv(output_file, index=False)

        successful += 1

        print(
            f"[{index}/{len(csv_files)}] "
            f"{station_name}: {len(df)} records"
        )

    except Exception as e:
        failed.append((filename, str(e)))
        print(f"ERROR: {filename} - {e}")

print("\n" + "=" * 55)
print("PREPROCESSING SUMMARY")
print("=" * 55)

print("Total CSV files:", len(csv_files))
print("Successful:", successful)
print("Failed:", len(failed))

if failed:
    print("\nFailed files:")
    for filename, reason in failed:
        print(filename, ":", reason)

print("\nAll station processing finished!")
