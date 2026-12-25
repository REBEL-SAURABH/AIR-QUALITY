
import joblib
import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics.pairwise import rbf_kernel


# ---------------- PATHS ----------------

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

TRAIN_PATH = os.path.join(
    BASE_DIR, "dataset/processed/model_train_data.csv"
)
VAL_PATH = os.path.join(
    BASE_DIR, "dataset/processed/validation_data.csv"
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

OUTPUT_PATH = os.path.join(
    BASE_DIR, "ml/evaluation/common_validation_predictions.csv"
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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- DATA LOADING ----------------

def get_selected_stations():
    stations = []

    for chunk in pd.read_csv(
        TRAIN_PATH,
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
    remaining = {s: MAX_ROWS_PER_STATION for s in selected_stations}
    parts = []

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):
        chunk = chunk[chunk[STATION_COL].isin(selected_stations)]

        if chunk.empty:
            continue

        for station, group in chunk.groupby(STATION_COL, sort=False):
            if remaining.get(station, 0) <= 0:
                continue

            take = group.head(remaining[station]).copy()
            parts.append(take)
            remaining[station] -= len(take)

        if all(value <= 0 for value in remaining.values()):
            break

    if not parts:
        raise ValueError(f"No selected station data found in {path}")

    data = pd.concat(parts, ignore_index=True)
    data[DATE_COL] = pd.to_datetime(data[DATE_COL], errors="coerce")

    data = data.dropna(subset=[DATE_COL, TARGET])
    data = data.sort_values(
        [STATION_COL, DATE_COL]
    ).reset_index(drop=True)

    return data


# ---------------- BI-LSTM MODEL ----------------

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
        last_output = output[:, -1, :]
        x = self.fc1(last_output)
        x = self.relu(x)
        x = self.dropout(x)
        return self.fc2(x)


# ---------------- MAIN ----------------

def main():

    print("\nLoading selected stations...")
    selected_stations = get_selected_stations()
    print("Selected stations:", len(selected_stations))

    print("\nLoading training context...")
    train_data = load_selected_data(
        TRAIN_PATH, selected_stations
    )

    print("\nLoading validation data...")
    val_data = load_selected_data(
        VAL_PATH, selected_stations
    )

    # Load GA-KELM
    print("\nLoading GA-KELM...")
    ga_model = joblib.load(GA_PATH)

    # Load BI-LSTM preprocessor
    print("Loading BI-LSTM preprocessor...")
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    # Support common dictionary key names
    imputer = preprocessor.get("imputer")
    scaler = preprocessor.get("scaler")
    lstm_features = preprocessor.get("features", FEATURES)

    if imputer is None or scaler is None:
        raise ValueError(
            "BI-LSTM preprocessor must contain 'imputer' and 'scaler'."
        )

    # Load BI-LSTM checkpoint
    print("Loading BI-LSTM checkpoint...")
    checkpoint = torch.load(
        LSTM_PATH, map_location=DEVICE, weights_only=False
    )

    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get(
            "model_state_dict",
            checkpoint.get("state_dict", checkpoint)
        )
    else:
        state_dict = checkpoint

    model = BiLSTM(input_size=len(lstm_features)).to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    # Build common validation records
    print("\nCreating common validation sequences...")

    results = []

    for station in selected_stations:

        train_station = train_data[
            train_data[STATION_COL] == station
        ].sort_values(DATE_COL)

        val_station = val_data[
            val_data[STATION_COL] == station
        ].sort_values(DATE_COL)

        if len(train_station) < SEQ_LEN:
            continue

        if val_station.empty:
            continue

        context = train_station.tail(SEQ_LEN)

        combined = pd.concat(
            [context, val_station],
            ignore_index=True
        ).sort_values(DATE_COL).reset_index(drop=True)

        # Keep validation rows only
        validation_dates = set(val_station[DATE_COL])

        raw_features = combined[FEATURES].replace(
            [np.inf, -np.inf], np.nan
        )

        transformed = scaler.transform(
            imputer.transform(raw_features)
        )

        sequences = []
        last_rows = []
        actuals = []
        dates = []

        for i in range(SEQ_LEN, len(combined)):

            current_date = combined.loc[i, DATE_COL]

            if current_date not in validation_dates:
                continue

            sequence = transformed[i - SEQ_LEN:i]
            last_row = combined.loc[i - 1, FEATURES].values

            sequences.append(sequence)
            last_rows.append(last_row)
            actuals.append(combined.loc[i, TARGET])
            dates.append(current_date)

        if not sequences:
            continue

        X_seq = np.asarray(sequences, dtype=np.float32)
        X_last = np.asarray(last_rows, dtype=np.float64)

        # BI-LSTM predictions
        with torch.no_grad():
            X_tensor = torch.tensor(
                X_seq, dtype=torch.float32
            ).to(DEVICE)

            lstm_predictions = (
                model(X_tensor).cpu().numpy().reshape(-1)
            )

        # GA-KELM predictions
        ga_features = ga_model.get("features", FEATURES)
        ga_X = X_last

        if ga_features != FEATURES:
            indices = [FEATURES.index(f) for f in ga_features]
            ga_X = X_last[:, indices]

        ga_X = ga_model["scaler"].transform(
            ga_model["imputer"].transform(ga_X)
        )

        kernel = rbf_kernel(
            ga_X,
            ga_model["X_train"],
            gamma=ga_model["gamma"]
        )

        ga_predictions = kernel @ ga_model["alpha"]
        ga_predictions = np.asarray(ga_predictions).reshape(-1)

        for j in range(len(actuals)):
            results.append({
                "Station": station,
                "From Date": dates[j],
                "Actual_PM2.5": float(actuals[j]),
                "GA_KELM_Prediction": float(ga_predictions[j]),
                "BI_LSTM_Prediction": float(lstm_predictions[j])
            })

        print(
            f"Station {station}: {len(actuals)} records processed"
        )

    if not results:
        raise ValueError("No common validation predictions generated.")

    output = pd.DataFrame(results)
    output = output.replace([np.inf, -np.inf], np.nan)
    output = output.dropna()

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)

    print("\n========== COMMON VALIDATION COMPLETE ==========")
    print("Total records:", len(output))
    print("GA-KELM RMSE:", np.sqrt(np.mean(
        (output["Actual_PM2.5"] -
         output["GA_KELM_Prediction"]) ** 2
    )))
    print("BI-LSTM RMSE:", np.sqrt(np.mean(
        (output["Actual_PM2.5"] -
         output["BI_LSTM_Prediction"]) ** 2
    )))
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
