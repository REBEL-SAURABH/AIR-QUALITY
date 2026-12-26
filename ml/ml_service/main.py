"""AirGuard ML API: next-hour PM2.5 forecast from a station's last 24 records."""

import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from forecaster import SENSORS, SEQ_LEN, HybridForecaster

MODEL_DIR = Path(__file__).resolve().parents[1] / "saved_models"
INDIA_TIME = timezone(timedelta(hours=5, minutes=30))
EPOCH = datetime(1970, 1, 1)

forecaster = HybridForecaster(MODEL_DIR)

app = FastAPI(
    title="AirGuard ML API",
    description="Hybrid GA-KELM and BI-LSTM PM2.5 forecasting",
    version="3.0.0",
)


class Record(BaseModel):
    timestamp: datetime
    # The dataset never goes above 1000
    pm25: float = Field(ge=0, le=1000, allow_inf_nan=False)
    features: dict[str, float | None] = {}


class PredictionRequest(BaseModel):
    records: list[Record] = Field(min_length=SEQ_LEN, max_length=SEQ_LEN)


def india_hour(timestamp):
    """Whole hours since 1970 in Indian time, as used in training."""
    if timestamp.tzinfo:
        timestamp = timestamp.astimezone(INDIA_TIME).replace(tzinfo=None)
    return int((timestamp - EPOCH).total_seconds() // 3600)


@app.get("/")
def home():
    return {"message": "Welcome to AirGuard ML API", "status": "running"}


@app.get("/health")
def health():
    return {"status": "healthy", "models_loaded": True}


def check_key(x_api_key: str = Header("")):
    """On the public internet only our backend may ask for forecasts."""
    key = os.environ.get("ML_API_KEY")
    if key and not secrets.compare_digest(x_api_key.encode(), key.encode()):
        raise HTTPException(401, "Missing or wrong API key")


@app.post("/predict", dependencies=[Depends(check_key)])
def predict(request: PredictionRequest):
    records = request.records
    hours = np.array([[india_hour(r.timestamp) for r in records]])

    if (np.diff(hours) <= 0).any():
        raise HTTPException(400, "Records must be in time order, one per hour at most")

    pm = np.array([[r.pm25 for r in records]])
    sensors = np.array([[
        [np.nan if r.features.get(name) is None else r.features[name] for name in SENSORS]
        for r in records
    ]], dtype=np.float64)

    result = forecaster.predict(pm, sensors, hours, hours[:, -1] + 1)

    return {
        "success": True,
        "prediction": {
            "ga_kelm_prediction": round(float(result["ga_kelm"][0]), 4),
            "bilstm_prediction": round(float(result["bilstm"][0]), 4),
            "hybrid_prediction": round(float(result["hybrid"][0]), 4),
            "weights": forecaster.weights,
            "forecast_for": records[-1].timestamp + timedelta(hours=1),
            "unit": "ug/m3",
        },
    }
