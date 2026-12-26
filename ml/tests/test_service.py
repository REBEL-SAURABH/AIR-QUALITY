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
    make_records(pm25=1001),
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


def test_the_api_key_is_required_when_one_is_set(monkeypatch):
    monkeypatch.setenv("ML_API_KEY", "right")
    body = {"records": make_records()}

    assert client.post("/predict", json=body).status_code == 401
    assert client.post("/predict", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/predict", json=body, headers={"X-API-Key": "right"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_numpy_bilstm_matches_pytorch():
    """The service runs the network without PyTorch; both must agree."""
    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forecasting"))
    from bilstm_model import BiLSTM, to_forecaster

    torch.manual_seed(0)
    model = BiLSTM(input_size=5, hidden_size=8).eval()
    # The last layer starts at zero, which would hide any difference
    torch.nn.init.normal_(model.head[-1].weight)
    x = torch.randn(6, 24, 5)

    with torch.no_grad():
        expected = model(x).numpy()
    actual = to_forecaster(model.state_dict(), {}).network(x.numpy())
    assert np.abs(expected).max() > 0.01
    assert actual == pytest.approx(expected, abs=1e-5)
