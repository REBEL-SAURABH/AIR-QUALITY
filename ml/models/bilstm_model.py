
import os
import random
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

TRAIN_FILE = os.path.join(
    BASE_DIR, "dataset", "processed", "train_data.csv"
)

TEST_FILE = os.path.join(
    BASE_DIR, "dataset", "processed", "test_data.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "ml", "saved_models")
MODEL_PATH = os.path.join(MODEL_DIR, "bilstm_model.pth")

RESULT_DIR = os.path.join(BASE_DIR, "ml", "evaluation")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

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

BATCH_SIZE = 128
EPOCHS = 10
HIDDEN_SIZE = 64
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)


# ==========================================
# LOAD LIMITED STATION DATA
# ==========================================

def load_station_data(file_path):

    print("\nLoading station data:", file_path)

    columns = ["Station", "From Date"] + FEATURES + [TARGET]

    station_frames = {}
    selected_stations = []

    for chunk in pd.read_csv(
        file_path,
        usecols=lambda col: col in columns,
        chunksize=50000,
        low_memory=False,
        on_bad_lines="skip"
    ):

        if "Station" not in chunk.columns:
            raise ValueError("Station column is missing.")

        chunk["Station"] = chunk["Station"].astype(str)

        if not selected_stations:
            selected_stations = (
                chunk["Station"].dropna().unique()[:MAX_STATIONS].tolist()
            )
            print("Selected stations:", len(selected_stations))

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

        chunk = chunk.dropna(
            subset=["From Date", TARGET]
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

        for station, group in chunk.groupby("Station"):

            if station not in station_frames:
                station_frames[station] = []

            current_count = sum(
                len(frame) for frame in station_frames[station]
            )

            remaining = MAX_ROWS_PER_STATION - current_count

            if remaining > 0:
                station_frames[station].append(
                    group.head(remaining)
                )

        if all(
            sum(len(f) for f in station_frames.get(s, []))
            >= MAX_ROWS_PER_STATION
            for s in selected_stations
        ):
            break

    result = {}

    for station, frames in station_frames.items():

        if not frames:
            continue

        data = pd.concat(frames, ignore_index=True)

        data = data.sort_values("From Date")
        data = data.drop_duplicates(
            subset=["From Date"]
        )

        if len(data) > SEQUENCE_LENGTH:
            result[station] = data

    print("Usable stations:", len(result))

    return result


# ==========================================
# CREATE SEQUENCES
# ==========================================

def create_sequences(station_data):

    X_sequences = []
    y_values = []

    for station, data in station_data.items():

        X = data[FEATURES].to_numpy(dtype=np.float32)
        y = data[TARGET].to_numpy(dtype=np.float32)

        for i in range(SEQUENCE_LENGTH, len(data)):

            X_sequences.append(
                X[i - SEQUENCE_LENGTH:i]
            )

            y_values.append(y[i])

    if not X_sequences:
        raise ValueError("No sequences could be created.")

    X_sequences = np.asarray(
        X_sequences,
        dtype=np.float32
    )

    y_values = np.asarray(
        y_values,
        dtype=np.float32
    )

    print("Created sequences:", len(X_sequences))

    return X_sequences, y_values


# ==========================================
# BI-LSTM ARCHITECTURE
# ==========================================

class BiLSTMModel(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=64
    ):

        super(BiLSTMModel, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )

        self.dropout = nn.Dropout(0.2)

        self.fc1 = nn.Linear(
            hidden_size * 2,
            32
        )

        self.relu = nn.ReLU()

        self.fc2 = nn.Linear(
            32,
            1
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        # Last time step representation
        output = output[:, -1, :]

        output = self.dropout(output)

        output = self.fc1(output)

        output = self.relu(output)

        output = self.fc2(output)

        return output


# ==========================================
# MAIN TRAINING PIPELINE
# ==========================================

if __name__ == "__main__":

    print("===================================")
    print(" AIRGUARD - BI-LSTM TRAINING")
    print("===================================")

    print("Device:", DEVICE)

    # Load data
    train_stations = load_station_data(TRAIN_FILE)
    test_stations = load_station_data(TEST_FILE)

    # Fit preprocessing only on training data
    train_frames = list(train_stations.values())

    train_features = pd.concat(
        [frame[FEATURES] for frame in train_frames],
        ignore_index=True
    )

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    train_imputed = imputer.fit_transform(
        train_features
    )

    scaler = StandardScaler()

    scaler.fit(train_imputed)

    # Transform station data
    for station, frame in train_stations.items():

        frame[FEATURES] = scaler.transform(
            imputer.transform(frame[FEATURES])
        )

    for station, frame in test_stations.items():

        frame[FEATURES] = scaler.transform(
            imputer.transform(frame[FEATURES])
        )

    # Create sequences
    X_train, y_train = create_sequences(train_stations)
    X_test, y_test = create_sequences(test_stations)

    # Convert to tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

    train_dataset = TensorDataset(X_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # Create model
    model = BiLSTMModel(
        input_size=len(FEATURES),
        hidden_size=HIDDEN_SIZE
    ).to(DEVICE)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Training
    print("\nStarting BI-LSTM training...")

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(batch_X)

            loss = criterion(
                predictions,
                batch_y
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {average_loss:.4f}"
        )

    # Evaluation
    print("\nEvaluating BI-LSTM...")

    model.eval()

    predictions_list = []

    with torch.no_grad():

        test_loader = DataLoader(
            TensorDataset(X_test),
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        for (batch_X,) in test_loader:

            batch_X = batch_X.to(DEVICE)

            predictions = model(batch_X)

            predictions_list.extend(
                predictions.cpu().numpy().flatten()
            )

    predictions = np.asarray(predictions_list)

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    print("\n========== BI-LSTM RESULTS ==========")
    print("MSE :", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("MAE :", round(mae, 4))
    print("=====================================")

    # Save model and preprocessing objects
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": len(FEATURES),
            "hidden_size": HIDDEN_SIZE,
            "sequence_length": SEQUENCE_LENGTH,
            "features": FEATURES
        },
        MODEL_PATH
    )

    joblib.dump(
        {
            "imputer": imputer,
            "scaler": scaler
        },
        os.path.join(MODEL_DIR, "bilstm_preprocessor.pkl")
    )

    # Save results
    pd.DataFrame([{
        "Model": "BI-LSTM",
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae
    }]).to_csv(
        os.path.join(RESULT_DIR, "bilstm_results.csv"),
        index=False
    )

    print("\nModel saved:", MODEL_PATH)
    print("BI-LSTM training completed successfully!")
