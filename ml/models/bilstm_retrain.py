
import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# =====================================
# PATHS
# =====================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "ml", "saved_models")
RESULT_DIR = os.path.join(BASE_DIR, "ml", "evaluation")

TRAIN_FILE = os.path.join(DATA_DIR, "model_train_data.csv")
VAL_FILE = os.path.join(DATA_DIR, "validation_data.csv")

MODEL_PATH = os.path.join(
    MODEL_DIR, "bilstm_retrained.pth"
)

PREPROCESSOR_PATH = os.path.join(
    MODEL_DIR, "bilstm_retrained_preprocessor.pkl"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# =====================================
# CONFIGURATION
# =====================================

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
DATE_COL = "From Date"
STATION_COL = "Station"

SEQUENCE_LENGTH = 24
MAX_STATIONS = 20
MAX_ROWS_PER_STATION = 5000
CHUNK_SIZE = 50000

EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 0.001

RANDOM_STATE = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =====================================
# BI-LSTM ARCHITECTURE
# =====================================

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


# =====================================
# SELECT SAME STATIONS
# =====================================

def select_stations():

    print("\nSelecting common stations...")

    stations = []

    for chunk in pd.read_csv(
        TRAIN_FILE,
        usecols=[STATION_COL],
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        for station in chunk[STATION_COL].dropna().astype(str).unique():

            if station not in stations:
                stations.append(station)

            if len(stations) >= MAX_STATIONS:
                break

        if len(stations) >= MAX_STATIONS:
            break

    if not stations:
        raise ValueError("No stations found.")

    print("Selected stations:", len(stations))

    return stations


# =====================================
# LOAD SELECTED STATION DATA
# =====================================

def load_station_data(file_path, selected_stations):

    print("\nLoading:", os.path.basename(file_path))

    columns = [
        STATION_COL, DATE_COL
    ] + FEATURES + [TARGET]

    station_frames = {}

    for chunk in pd.read_csv(
        file_path,
        usecols=lambda col: col in columns,
        chunksize=CHUNK_SIZE,
        low_memory=False,
        on_bad_lines="skip"
    ):

        chunk = chunk.reindex(columns=columns)

        chunk[STATION_COL] = chunk[STATION_COL].astype(str)

        chunk = chunk[
            chunk[STATION_COL].isin(selected_stations)
        ].copy()

        if chunk.empty:
            continue

        chunk[DATE_COL] = pd.to_datetime(
            chunk[DATE_COL], errors="coerce"
        )

        for col in FEATURES + [TARGET]:
            chunk[col] = pd.to_numeric(
                chunk[col], errors="coerce"
            )

        chunk = chunk.replace(
            [np.inf, -np.inf], np.nan
        )

        chunk = chunk.dropna(
            subset=[DATE_COL, TARGET]
        )

        for station, group in chunk.groupby(STATION_COL):

            current = sum(
                len(frame)
                for frame in station_frames.get(station, [])
            )

            remaining = MAX_ROWS_PER_STATION - current

            if remaining > 0:

                station_frames.setdefault(station, []).append(
                    group.head(remaining)
                )

        if all(
            sum(len(frame) for frame in station_frames.get(s, []))
            >= MAX_ROWS_PER_STATION
            for s in selected_stations
        ):
            break

    result = {}

    for station, frames in station_frames.items():

        if not frames:
            continue

        data = pd.concat(frames, ignore_index=True)

        data = data.sort_values(DATE_COL)
        data = data.drop_duplicates(
            subset=[DATE_COL]
        )

        result[station] = data.reset_index(drop=True)

    print("Loaded stations:", len(result))

    return result


# =====================================
# CREATE SEQUENCES
# =====================================

def create_train_sequences(data_by_station, imputer, scaler):

    sequences = []
    targets = []

    for station, data in data_by_station.items():

        if len(data) <= SEQUENCE_LENGTH:
            continue

        X = data[FEATURES].to_numpy(dtype=np.float64)
        y = data[TARGET].to_numpy(dtype=np.float32)

        X = imputer.transform(X)
        X = scaler.transform(X)

        for i in range(SEQUENCE_LENGTH, len(data)):

            sequences.append(
                X[i - SEQUENCE_LENGTH:i]
            )

            targets.append(y[i])

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(targets, dtype=np.float32)
    )


def create_validation_sequences(
    train_data,
    val_data,
    imputer,
    scaler
):

    sequences = []
    targets = []

    for station, val in val_data.items():

        if station not in train_data:
            continue

        train = train_data[station]

        if len(train) < SEQUENCE_LENGTH:
            continue

        # Use previous 24 training observations as context
        context = train.tail(SEQUENCE_LENGTH)

        combined = pd.concat(
            [context, val],
            ignore_index=True
        )

        X = combined[FEATURES].to_numpy(dtype=np.float64)
        y = combined[TARGET].to_numpy(dtype=np.float32)

        X = imputer.transform(X)
        X = scaler.transform(X)

        # Every validation row gets a preceding 24-hour window
        for i in range(SEQUENCE_LENGTH, len(combined)):

            sequences.append(
                X[i - SEQUENCE_LENGTH:i]
            )

            targets.append(y[i])

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(targets, dtype=np.float32)
    )


# =====================================
# TRAINING
# =====================================

def train_model(model, train_loader, val_loader):

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE).view(-1, 1)

            optimizer.zero_grad()

            output = model(batch_X)

            loss = criterion(output, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Validation loss
        model.eval()
        val_loss = 0

        with torch.no_grad():

            for batch_X, batch_y in val_loader:

                batch_X = batch_X.to(DEVICE)
                batch_y = batch_y.to(DEVICE).view(-1, 1)

                output = model(batch_X)

                val_loss += criterion(
                    output, batch_y
                ).item()

        print(
            f"Epoch {epoch + 1}/{EPOCHS}"
            f" | Train Loss: {total_loss / len(train_loader):.4f}"
            f" | Validation Loss: {val_loss / len(val_loader):.4f}"
        )


# =====================================
# PREDICTIONS
# =====================================

def get_predictions(model, loader):

    model.eval()
    predictions = []

    with torch.no_grad():

        for batch_X, _ in loader:

            batch_X = batch_X.to(DEVICE)

            output = model(batch_X)

            predictions.extend(
                output.cpu().numpy().flatten()
            )

    return np.asarray(predictions)


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":

    print("\n================================")
    print(" AIRGUARD - BI-LSTM RETRAINING")
    print("================================")

    print("Device:", DEVICE)

    # Same stations for train and validation
    selected_stations = select_stations()

    train_data = load_station_data(
        TRAIN_FILE, selected_stations
    )

    val_data = load_station_data(
        VAL_FILE, selected_stations
    )

    # Fit preprocessing only on training rows
    print("\nFitting preprocessing...")

    train_features = np.vstack([
        data[FEATURES].to_numpy(dtype=np.float64)
        for data in train_data.values()
        if len(data) > 0
    ])

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    scaler = StandardScaler()

    train_features = imputer.fit_transform(train_features)
    scaler.fit(train_features)

    # Create sequences
    print("\nCreating training sequences...")

    X_train, y_train = create_train_sequences(
        train_data, imputer, scaler
    )

    print("Training sequences:", len(y_train))

    print("\nCreating validation sequences...")

    X_val, y_val = create_validation_sequences(
        train_data, val_data, imputer, scaler
    )

    print("Validation sequences:", len(y_val))

    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Not enough sequences for training.")

    # PyTorch datasets
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )

    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Initialize model
    model = BiLSTMModel(
        input_size=len(FEATURES),
        hidden_size=64
    ).to(DEVICE)

    # Train
    print("\nStarting BI-LSTM training...")

    train_model(
        model,
        train_loader,
        val_loader
    )

    # Validation predictions
    predictions = get_predictions(
        model, val_loader
    )

    mse = mean_squared_error(y_val, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_val, predictions)

    print("\n========== VALIDATION RESULTS ==========")
    print("MSE :", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("MAE :", round(mae, 4))
    print("Validation Records:", len(y_val))
    print("========================================")

    # Save new model
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": len(FEATURES),
            "hidden_size": 64,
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
        PREPROCESSOR_PATH
    )

    # Save validation results
    pd.DataFrame([{
        "Model": "BI-LSTM Retrained",
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "Validation Records": len(y_val)
    }]).to_csv(
        os.path.join(
            RESULT_DIR,
            "bilstm_retrained_results.csv"
        ),
        index=False
    )

    print("\nNew model saved:", MODEL_PATH)
    print("Preprocessor saved:", PREPROCESSOR_PATH)
    print("\nBI-LSTM retraining completed!")
