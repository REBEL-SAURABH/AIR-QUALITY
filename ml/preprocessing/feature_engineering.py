
import pandas as pd
import os

INPUT_FILE = "dataset/processed/india_model_data.csv"
OUTPUT_FILE = "dataset/processed/india_features.csv"

print("Loading model dataset...")

data = pd.read_csv(INPUT_FILE, parse_dates=["From Date"])

data = data.sort_values(["Station", "From Date"])

print("Creating time features...")

data["Hour"] = data["From Date"].dt.hour
data["Day"] = data["From Date"].dt.day
data["Month"] = data["From Date"].dt.month
data["DayOfWeek"] = data["From Date"].dt.dayofweek
data["Year"] = data["From Date"].dt.year

print("Creating PM2.5 lag features...")

grouped = data.groupby("Station")["PM2.5 (ug/m3)"]

data["PM2.5_Lag1"] = grouped.shift(1)
data["PM2.5_Lag2"] = grouped.shift(2)
data["PM2.5_Lag3"] = grouped.shift(3)
data["PM2.5_Lag24"] = grouped.shift(24)

data["PM2.5_Rolling24"] = (
    data.groupby("Station")["PM2.5 (ug/m3)"]
    .transform(lambda x: x.shift(1).rolling(24).mean())
)

data = data.dropna(
    subset=["PM2.5_Lag1", "PM2.5_Lag2",
            "PM2.5_Lag3", "PM2.5_Lag24",
            "PM2.5_Rolling24"]
)

data.to_csv(OUTPUT_FILE, index=False)

print("\nFEATURE ENGINEERING COMPLETED")
print("Records:", len(data))
print("Stations:", data["Station"].nunique())
print("Features:", len(data.columns))
print("Saved:", OUTPUT_FILE)
