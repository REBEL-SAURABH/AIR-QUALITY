
import os
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics.pairwise import rbf_kernel


# ---------------- PATHS ----------------

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

VAL_PATH = os.path.join(
    BASE_DIR, "dataset/processed/validation_data.csv"
)

TEST_PATH = os.path.join(
    BASE_DIR, "dataset/processed/test_data.csv"
)

GA_PATH = os.path.join(
    BASE_DIR, "ml/saved_models/ga_kelm_retrained.pkl"
)

LSTM_PATH = os.path.join(
    BASE_DIR, "ml/saved_models/bilstm_retrained.pth"
)

PREPROCESSOR_PATH = os.path.join(
    BASE_DIR, "ml/saved_models/bilstm_retrained_preprocessor.pkl"
)

WEIGHTS_PATH = os.path.join(
    BASE_DIR, "ml/saved_models/hybrid_weights.json"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "ml/evaluation/final_hybrid_test_results.csv"
)

TARGET = "PM2.5 (ug/m3)"
STATION_COL = "Station"
DATE_COL = "From Date"

FEATURES = [
    "PM10 (ug/m3)", "NO (ug/m3)", "NO2 (ug/m3)",
    "NOx (ppb)", "NH3 (ug/m3)", "SO2 (ug/m3)",
    "CO (mg/m3)", "Ozone (ug/m3)", "Temp (degree C)",
    "RH (%)", "WS (m/s)", "WD (deg)", "SR (W/mt2)",
    "VWS (m/s)", "RF (mm)", "AT (degree C)",
    "Hour", "Day", "Month", "DayOfWeek",
    "PM2.5_Lag1", "PM2.5_Lag2", "PM2.5_Lag3",
    "PM2.5_Lag24", "PM2.5_Rolling24"
]

SEQ_LEN = 24
MAX_STATIONS = 20
MAX_ROWS_PER_STATION = 5000
CHUNK_SIZE = 200000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------- BI-LSTM ----------------

class BiLSTM(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc1 = nn.Linear(hidden_size * 2, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        output, _ = self.lstm(x)

        x = output[:, -1, :]
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)

        return self.fc2(x)


# ---------------- DATA LOADING ----------------

def get_selected_stations():

    stations = []

    for chunk in pd.read_csv(
        VAL_PATH,
        usecols=[STATION_COL],
        chunksize=CHUNK_SIZE
    ):

        for station in chunk[STATION_COL].dropna().unique():

            if station not in stations:
                stations.append(station)

            if len(stations) == MAX_STATIONS:
                return stations

    return stations


def load_selected_data(path, selected_stations):

    remaining = {
        station: MAX_ROWS_PER_STATION
        for station in selected_stations
    }

    parts = []

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):

        chunk = chunk[
            chunk[STATION_COL].isin(selected_stations)
        ]

        if chunk.empty:
            continue

        for station, group in chunk.groupby(
            STATION_COL, sort=False
        ):

            if remaining.get(station, 0) <= 0:
                continue

            take = group.head(
                remaining[station]
            ).copy()

            parts.append(take)
            remaining[station] -= len(take)

        if all(value <= 0 for value in remaining.values()):
            break

    if not parts:
        raise ValueError(f"No data found in {path}")

    data = pd.concat(parts, ignore_index=True)

    data[DATE_COL] = pd.to_datetime(
        data[DATE_COL], errors="coerce"
    )

    data = data.dropna(
        subset=[DATE_COL, TARGET]
    )

    return data.sort_values(
        [STATION_COL, DATE_COL]
    ).reset_index(drop=True)


# ---------------- METRICS ----------------

def calculate_metrics(actual, predicted):

    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)

    return mse, rmse, mae


# ---------------- MAIN ----------------

def main():

    print("\n========== FINAL HYBRID TESTING ==========")

    # Load fixed validation weights
    with open(WEIGHTS_PATH, "r") as file:
        weights = json.load(file)

    ga_weight = weights["ga_kelm_weight"]
    lstm_weight = weights["bilstm_weight"]

    print("GA-KELM Weight:", ga_weight)
    print("BI-LSTM Weight:", lstm_weight)

    if not np.isclose(ga_weight + lstm_weight, 1.0):
        raise ValueError("Hybrid weights must add up to 1.")

    # Load models
    print("\nLoading GA-KELM...")
    ga_model = joblib.load(GA_PATH)

    print("Loading BI-LSTM preprocessor...")
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    lstm_features = preprocessor.get(
        "features", FEATURES
    )

    imputer = preprocessor["imputer"]
    scaler = preprocessor["scaler"]

    print("Loading BI-LSTM checkpoint...")
    checkpoint = torch.load(
        LSTM_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get(
            "model_state_dict",
            checkpoint.get("state_dict", checkpoint)
        )
    else:
        state_dict = checkpoint

    model = BiLSTM(
        input_size=len(lstm_features)
    ).to(DEVICE)

    model.load_state_dict(state_dict)
    model.eval()

    # Select same stations used in training
    print("\nSelecting stations...")
    selected_stations = get_selected_stations()

    print("Selected stations:", len(selected_stations))

    # Validation context + untouched test records
    print("\nLoading validation context...")
    val_data = load_selected_data(
        VAL_PATH, selected_stations
    )

    print("Loading test data...")
    test_data = load_selected_data(
        TEST_PATH, selected_stations
    )

    results = []

    print("\nGenerating test predictions...")

    for station in selected_stations:

        val_station = val_data[
            val_data[STATION_COL] == station
        ].sort_values(DATE_COL)

        test_station = test_data[
            test_data[STATION_COL] == station
        ].sort_values(DATE_COL)

        if len(val_station) < SEQ_LEN:
            continue

        if test_station.empty:
            continue

        context = val_station.tail(SEQ_LEN)

        combined = pd.concat(
            [context, test_station],
            ignore_index=True
        ).sort_values(DATE_COL).reset_index(drop=True)

        test_dates = set(test_station[DATE_COL])

        # BI-LSTM feature transformation
        lstm_raw = combined[lstm_features].replace(
            [np.inf, -np.inf], np.nan
        )

        lstm_transformed = scaler.transform(
            imputer.transform(lstm_raw)
        )

        sequences = []
        ga_rows = []
        actuals = []
        dates = []

        for i in range(SEQ_LEN, len(combined)):

            current_date = combined.loc[i, DATE_COL]

            if current_date not in test_dates:
                continue

            sequences.append(
                lstm_transformed[i - SEQ_LEN:i]
            )

            ga_rows.append(
                combined.loc[i - 1, FEATURES].values
            )

            actuals.append(
                combined.loc[i, TARGET]
            )

            dates.append(current_date)

        if not sequences:
            continue

        X_seq = np.asarray(
            sequences, dtype=np.float32
        )

        X_ga = np.asarray(
            ga_rows, dtype=np.float64
        )

        # BI-LSTM predictions
        with torch.no_grad():

            X_tensor = torch.tensor(
                X_seq, dtype=torch.float32
            ).to(DEVICE)

            lstm_predictions = (
                model(X_tensor)
                .cpu()
                .numpy()
                .reshape(-1)
            )

        # GA-KELM predictions
        ga_features = ga_model["features"]

        if ga_features != FEATURES:
            indices = [
                FEATURES.index(feature)
                for feature in ga_features
            ]

            X_ga = X_ga[:, indices]

        X_ga = ga_model["scaler"].transform(
            ga_model["imputer"].transform(X_ga)
        )

        kernel = rbf_kernel(
            X_ga,
            ga_model["X_train"],
            gamma=ga_model["gamma"]
        )

        ga_predictions = (
            kernel @ ga_model["alpha"]
        ).reshape(-1)

        # Hybrid predictions
        hybrid_predictions = (
            ga_weight * ga_predictions
            + lstm_weight * lstm_predictions
        )

        for i in range(len(actuals)):

            results.append({
                "Station": station,
                "From Date": dates[i],
                "Actual_PM2.5": float(actuals[i]),
                "GA_KELM_Prediction": float(ga_predictions[i]),
                "BI_LSTM_Prediction": float(lstm_predictions[i]),
                "Hybrid_Prediction": float(hybrid_predictions[i])
            })

        print(
            f"Station {station}: "
            f"{len(actuals)} records processed"
        )

    if not results:
        raise ValueError("No test predictions generated.")

    output = pd.DataFrame(results)

    output = output.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    actual = output["Actual_PM2.5"].values

    ga_pred = output["GA_KELM_Prediction"].values
    lstm_pred = output["BI_LSTM_Prediction"].values
    hybrid_pred = output["Hybrid_Prediction"].values

    # Final metrics
    ga_metrics = calculate_metrics(actual, ga_pred)
    lstm_metrics = calculate_metrics(actual, lstm_pred)
    hybrid_metrics = calculate_metrics(actual, hybrid_pred)

    os.makedirs(
        os.path.dirname(OUTPUT_PATH),
        exist_ok=True
    )

    output.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n========== FINAL TEST RESULTS ==========")

    print("Test Records:", len(output))

    print(
        f"\nGA-KELM  | MSE: {ga_metrics[0]:.4f} "
        f"| RMSE: {ga_metrics[1]:.4f} "
        f"| MAE: {ga_metrics[2]:.4f}"
    )

    print(
        f"BI-LSTM  | MSE: {lstm_metrics[0]:.4f} "
        f"| RMSE: {lstm_metrics[1]:.4f} "
        f"| MAE: {lstm_metrics[2]:.4f}"
    )

    print(
        f"HYBRID   | MSE: {hybrid_metrics[0]:.4f} "
        f"| RMSE: {hybrid_metrics[1]:.4f} "
        f"| MAE: {hybrid_metrics[2]:.4f}"
    )

    print("\nResults saved:", OUTPUT_PATH)
    print("\n========== TESTING COMPLETE ==========")


if __name__ == "__main__":
    main()
