
import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics.pairwise import rbf_kernel

# ==========================================
# PATHS
# ==========================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

TEST_FILE = os.path.join(
    BASE_DIR, "dataset", "processed", "test_data.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "ml", "saved_models")
RESULT_DIR = os.path.join(BASE_DIR, "ml", "evaluation")

GA_PATH = os.path.join(MODEL_DIR, "ga_kelm_model.pkl")
BI_PATH = os.path.join(MODEL_DIR, "bilstm_model.pth")
BI_PREPROCESSOR_PATH = os.path.join(
    MODEL_DIR, "bilstm_preprocessor.pkl"
)

os.makedirs(RESULT_DIR, exist_ok=True)

# ==========================================
# CONFIGURATION
# ==========================================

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

TARGET = "PM2.5 (ug/m3)"
SEQUENCE_LENGTH = 24

MAX_STATIONS = 20
MAX_ROWS_PER_STATION = 5000
CHUNK_SIZE = 50000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# BI-LSTM ARCHITECTURE
# Must match the trained model
# ==========================================

class BiLSTMModel(nn.Module):

    def __init__(self, input_size, hidden_size=64):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )

        self.dropout = nn.Dropout(0.2)
        self.fc1 = nn.Linear(hidden_size * 2, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):

        output, _ = self.lstm(x)
        output = output[:, -1, :]
        output = self.dropout(output)
        output = self.fc1(output)
        output = self.relu(output)

        return self.fc2(output)


# ==========================================
# LOAD COMMON TEST SEQUENCES
# ==========================================

def load_test_sequences():

    print("\nLoading common test sequences...")

    columns = ["Station", "From Date"] + FEATURES + [TARGET]

    station_frames = {}
    selected_stations = []

    for chunk in pd.read_csv(
        TEST_FILE,
        usecols=lambda col: col in columns,
        chunksize=CHUNK_SIZE,
        low_memory=False,
        on_bad_lines="skip"
    ):

        chunk["Station"] = chunk["Station"].astype(str)

        if not selected_stations:
            selected_stations = (
                chunk["Station"].dropna()
                .unique()[:MAX_STATIONS].tolist()
            )

        chunk = chunk[
            chunk["Station"].isin(selected_stations)
        ].copy()

        if chunk.empty:
            continue

        chunk["From Date"] = pd.to_datetime(
            chunk["From Date"],
            errors="coerce"
        )

        chunk[TARGET] = pd.to_numeric(
            chunk[TARGET],
            errors="coerce"
        )

        for feature in FEATURES:
            chunk[feature] = pd.to_numeric(
                chunk[feature],
                errors="coerce"
            )

        chunk[FEATURES] = chunk[FEATURES].replace(
            [np.inf, -np.inf],
            np.nan
        )

        chunk = chunk.dropna(
            subset=["From Date", TARGET]
        )

        for station, group in chunk.groupby("Station"):

            if station not in station_frames:
                station_frames[station] = []

            current_count = sum(
                len(frame)
                for frame in station_frames[station]
            )

            remaining = MAX_ROWS_PER_STATION - current_count

            if remaining > 0:
                station_frames[station].append(
                    group.head(remaining)
                )

        if all(
            sum(len(frame) for frame in station_frames.get(s, []))
            >= MAX_ROWS_PER_STATION
            for s in selected_stations
        ):
            break

    sequences = []
    targets = []
    last_features = []

    for station, frames in station_frames.items():

        if not frames:
            continue

        data = pd.concat(frames, ignore_index=True)

        data = data.sort_values("From Date")
        data = data.drop_duplicates(
            subset=["From Date"]
        )

        if len(data) <= SEQUENCE_LENGTH:
            continue

        X = data[FEATURES].to_numpy(dtype=np.float64)
        y = data[TARGET].to_numpy(dtype=np.float64)

        for i in range(SEQUENCE_LENGTH, len(data)):

            sequences.append(
                X[i - SEQUENCE_LENGTH:i]
            )

            last_features.append(X[i - 1])
            targets.append(y[i])

    if not sequences:
        raise ValueError("No test sequences were created.")

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(last_features, dtype=np.float64),
        np.asarray(targets, dtype=np.float64)
    )


# ==========================================
# MAIN HYBRID PIPELINE
# ==========================================

if __name__ == "__main__":

    print("===================================")
    print(" AIRGUARD - HYBRID MODEL")
    print("===================================")

    # Load saved GA-KELM
    print("\nLoading GA-KELM model...")

    ga_model = joblib.load(GA_PATH)

    # Load saved BI-LSTM
    print("Loading BI-LSTM model...")

    checkpoint = torch.load(
        BI_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    bi_model = BiLSTMModel(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"]
    ).to(DEVICE)

    bi_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    bi_model.eval()

    bi_preprocessor = joblib.load(
        BI_PREPROCESSOR_PATH
    )

    bi_imputer = bi_preprocessor["imputer"]
    bi_scaler = bi_preprocessor["scaler"]

    # Load common test data
    X_sequences, X_last, y_true = load_test_sequences()

    print("Common test sequences:", len(y_true))

    # ======================================
    # GA-KELM PREDICTIONS
    # ======================================

    print("\nGenerating GA-KELM predictions...")

    ga_X = ga_model["imputer"].transform(X_last)
    ga_X = ga_model["scaler"].transform(ga_X)

    ga_kernel = rbf_kernel(
        ga_X,
        ga_model["X_train"],
        gamma=ga_model["gamma"]
    )

    ga_predictions = (
        ga_kernel @ ga_model["alpha"]
    ).flatten()

    # ======================================
    # BI-LSTM PREDICTIONS
    # ======================================

    print("Generating BI-LSTM predictions...")

    n, seq_len, feature_count = X_sequences.shape

    bi_X = bi_imputer.transform(
        X_sequences.reshape(-1, feature_count)
    )

    bi_X = bi_scaler.transform(bi_X)

    bi_X = bi_X.reshape(
        n, seq_len, feature_count
    )

    bi_tensor = torch.tensor(
        bi_X,
        dtype=torch.float32
    )

    bi_predictions = []

    with torch.no_grad():

        for start in range(0, n, 128):

            batch = bi_tensor[start:start + 128].to(DEVICE)

            output = bi_model(batch)

            bi_predictions.extend(
                output.cpu().numpy().flatten()
            )

    bi_predictions = np.asarray(bi_predictions)

    # ======================================
    # HYBRID PREDICTIONS
    # ======================================

    print("\nCombining model predictions...")

    GA_WEIGHT = 0.5
    BI_WEIGHT = 0.5

    hybrid_predictions = (
        GA_WEIGHT * ga_predictions
        + BI_WEIGHT * bi_predictions
    )

    # ======================================
    # EVALUATION
    # ======================================

    def evaluate(name, actual, predicted):

        mse = mean_squared_error(actual, predicted)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actual, predicted)

        print(f"\n{name}")
        print("MSE :", round(mse, 4))
        print("RMSE:", round(rmse, 4))
        print("MAE :", round(mae, 4))

        return {
            "Model": name,
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae
        }

    results = []

    results.append(
        evaluate("GA-KELM", y_true, ga_predictions)
    )

    results.append(
        evaluate("BI-LSTM", y_true, bi_predictions)
    )

    results.append(
        evaluate("Hybrid GA-KELM + BI-LSTM",
                 y_true, hybrid_predictions)
    )

    results_df = pd.DataFrame(results)

    results_path = os.path.join(
        RESULT_DIR,
        "hybrid_comparison.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    # Save sample predictions
    predictions_path = os.path.join(
        RESULT_DIR,
        "hybrid_predictions.csv"
    )

    pd.DataFrame({
        "Actual_PM2.5": y_true,
        "GA_KELM_Prediction": ga_predictions,
        "BI_LSTM_Prediction": bi_predictions,
        "Hybrid_Prediction": hybrid_predictions
    }).to_csv(
        predictions_path,
        index=False
    )

    print("\n========== FINAL COMPARISON ==========")
    print(results_df.to_string(index=False))
    print("======================================")

    print("\nComparison saved:", results_path)
    print("Predictions saved:", predictions_path)

    print("\nHybrid evaluation completed!")
