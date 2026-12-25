"""ML service tests: venv\\Scripts\\python.exe -m pytest ml/tests"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml_service"))

from forecaster import SENSORS, hour_gaps, window_scale  # noqa: E402
from main import app, india_hour  # noqa: E402

client = TestClient(app)
START = datetime(2023, 3, 30, 18, 30, tzinfo=timezone.utc)


def make_records(pm25=60.0, count=24, **features):
    return [{
        "timestamp": (START + timedelta(hours=i)).isoformat(),
        "pm25": pm25, "features": features,
    } for i in range(count)]


def predict(records):
    return client.post("/predict", json={"records": records})


def test_health():
    assert client.get("/health").json()["status"] == "healthy"


def test_forecast_is_for_the_next_hour_and_close_to_steady_air():
    response = predict(make_records(60.0))
    result = response.json()["prediction"]

    assert response.status_code == 200
    assert datetime.fromisoformat(result["forecast_for"]) == START + timedelta(hours=24)
    for model in ("ga_kelm", "bilstm", "hybrid"):
        assert 40 < result[f"{model}_prediction"] < 80


def test_hybrid_is_the_weighted_average():
    result = predict(make_records(60.0)).json()["prediction"]
    weights = result["weights"]
    expected = (weights["ga_kelm"] * result["ga_kelm_prediction"]
                + weights["bilstm"] * result["bilstm_prediction"])

    assert sum(weights.values()) == pytest.approx(1)
    assert result["hybrid_prediction"] == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize("pm25", [0, 1, 999])
def test_extreme_air_never_gives_a_negative_forecast(pm25):
    assert predict(make_records(pm25)).json()["prediction"]["hybrid_prediction"] >= 0


def test_missing_sensors_are_allowed():
    empty = predict(make_records(60.0))
    nulls = predict(make_records(60.0, **{name: None for name in SENSORS}))

    assert empty.json() == nulls.json()


@pytest.mark.parametrize("records", [
    [], make_records(count=23), make_records(count=25), make_records(pm25=-5),
])
def test_invalid_records_are_rejected(records):
    assert predict(records).status_code == 422


def test_records_out_of_order_are_rejected():
    assert predict(make_records()[::-1]).status_code == 400


def test_times_are_converted_to_indian_time():
    utc = datetime(2023, 3, 31, 17, 30, tzinfo=timezone.utc)
    assert india_hour(utc) == india_hour(datetime(2023, 3, 31, 23, 0))


def test_gaps_and_scale():
    hours = np.array([[0, 1, 5]])
    assert hour_gaps(hours, np.array([6])).tolist() == [[1, 4, 1]]
    assert window_scale(np.array([[20.0, 40.0]])).tolist() == [10 + (30 + 40) / 2]
