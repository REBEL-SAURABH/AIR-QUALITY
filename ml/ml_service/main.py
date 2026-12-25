
import os
import json
import joblib
import numpy as np
import torch
import torch.nn as nn

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.metrics.pairwise import rbf_kernel


# ================= PATHS =================

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GA_PATH = PROJECT_ROOT / "ml" / "saved_models" / "ga_kelm_retrained.pkl"
LSTM_PATH = PROJECT_ROOT / "ml" / "saved_models" / "bilstm_retrained.pth"
PREPROCESSOR_PATH = PROJECT_ROOT / "ml" / "saved_models" / "bilstm_retrained_preprocessor.pkl"
WEIGHTS_PATH = PROJECT_ROOT / "ml" / "saved_models" / "hybrid_weights.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEQ_LEN = 24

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


# ================= BI-LSTM =================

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


# ================= LOAD MODELS =================

print("Loading AirGuard ML models...")

ga_model = joblib.load(GA_PATH)

preprocessor = joblib.load(PREPROCESSOR_PATH)

lstm_features = preprocessor.get("features", FEATURES)

lstm_imputer = preprocessor["imputer"]
lstm_scaler = preprocessor["scaler"]

with open(WEIGHTS_PATH, "r") as file:
    weights = json.load(file)

GA_WEIGHT = weights["ga_kelm_weight"]
LSTM_WEIGHT = weights["bilstm_weight"]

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

lstm_model = BiLSTM(
    input_size=len(lstm_features)
).to(DEVICE)

lstm_model.load_state_dict(state_dict)
lstm_model.eval()

print("GA-KELM loaded successfully")
print("BI-LSTM loaded successfully")
print("Hybrid weights loaded successfully")


# ================= FASTAPI =================

app = FastAPI(
    title="AirGuard ML API",
    description="Hybrid GA-KELM and BI-LSTM PM2.5 Forecasting API",
    version="1.0.0"
)


# ================= REQUEST SCHEMA =================

class PredictionRequest(BaseModel):

    sequence: list[list[float | None]] = Field(
        ...,
        description="24 consecutive records with 25 features each"
    )


# ================= PREDICTION =================

def predict_hybrid(sequence):

    X = np.array(sequence, dtype=np.float64)

    if X.shape != (SEQ_LEN, len(FEATURES)):
        raise ValueError(
            f"Expected shape (24, {len(FEATURES)}), "
            f"received {X.shape}"
        )

    if np.isinf(X).any():
        raise ValueError("Input contains infinite values")

    # GA-KELM uses the latest feature row
    ga_features = ga_model["features"]

    ga_input = X[-1:, :]

    if ga_features != FEATURES:
        indices = [
            FEATURES.index(feature)
            for feature in ga_features
        ]
        ga_input = ga_input[:, indices]

    ga_input = ga_model["imputer"].transform(ga_input)
    ga_input = ga_model["scaler"].transform(ga_input)

    kernel = rbf_kernel(
        ga_input,
        ga_model["X_train"],
        gamma=ga_model["gamma"]
    )

    ga_prediction = float(
        (kernel @ ga_model["alpha"]).reshape(-1)[0]
    )

    # BI-LSTM uses all 24 records
    lstm_indices = [
        FEATURES.index(feature)
        for feature in lstm_features
    ]

    lstm_input = X[:, lstm_indices]

    lstm_input = lstm_imputer.transform(lstm_input)
    lstm_input = lstm_scaler.transform(lstm_input)

    tensor = torch.tensor(
        lstm_input,
        dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        lstm_prediction = float(
            lstm_model(tensor).cpu().numpy().reshape(-1)[0]
        )

    # Hybrid weighted prediction
    hybrid_prediction = (
        GA_WEIGHT * ga_prediction
        + LSTM_WEIGHT * lstm_prediction
    )

    return {
        "ga_kelm_prediction": round(ga_prediction, 4),
        "bilstm_prediction": round(lstm_prediction, 4),
        "hybrid_prediction": round(hybrid_prediction, 4),
        "weights": {
            "ga_kelm": GA_WEIGHT,
            "bilstm": LSTM_WEIGHT
        },
        "unit": "ug/m3"
    }


# ================= API ROUTES =================

@app.get("/")
def home():

    return {
        "message": "Welcome to AirGuard ML API",
        "status": "running",
        "model": "Hybrid GA-KELM + BI-LSTM"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "models_loaded": True,
        "device": str(DEVICE)
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    try:
        result = predict_hybrid(request.sequence)

        return {
            "success": True,
            "prediction": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
