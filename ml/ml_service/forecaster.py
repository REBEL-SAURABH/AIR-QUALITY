"""Shared forecasting code: feature building, models and prediction.

Training (ml/forecasting) and the live service (main.py) both import this file,
so the inputs a model is trained on are always the inputs it is served.

The forecast: given a station's last 24 records, predict the next PM2.5 value.
Models predict the *change* from the last reading, divided by a per-window scale,
so clean and heavily polluted stations look alike to them.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SEQ_LEN = 24

SENSORS = [
    "PM10 (ug/m3)", "NO (ug/m3)", "NO2 (ug/m3)", "NOx (ppb)", "NH3 (ug/m3)",
    "SO2 (ug/m3)", "CO (mg/m3)", "Ozone (ug/m3)", "Temp (degree C)", "RH (%)",
    "WS (m/s)", "WD (deg)", "SR (W/mt2)", "VWS (m/s)", "RF (mm)", "AT (degree C)",
]
WIND_DIRECTION = SENSORS.index("WD (deg)")
PM10 = SENSORS.index("PM10 (ug/m3)")

HOURS_PER_YEAR = 24 * 365.25


# ================= INPUTS =================

def cyclic(value, period):
    angle = 2 * np.pi * value / period
    return np.stack([np.sin(angle), np.cos(angle)], axis=-1)


def window_scale(pm):
    """Typical PM2.5 size in a window; used to normalise changes."""
    return 10 + (pm.mean(axis=1) + pm[:, -1]) / 2


def expand_sensors(sensors):
    """Replace wind direction in degrees with sine and cosine (359 is near 0)."""
    wind = cyclic(sensors[..., WIND_DIRECTION], 360)
    return np.concatenate(
        [np.delete(sensors, WIND_DIRECTION, axis=-1), wind], axis=-1
    )


def fit_sensor_stats(sensors):
    """Training-only statistics for clipping, filling and scaling sensors."""
    x = expand_sensors(sensors.reshape(-1, len(SENSORS)))
    low, median, high = np.nanpercentile(x, [0.5, 50, 99.5], axis=0)
    filled = np.where(np.isnan(x), median, np.clip(x, low, high))
    std = filled.std(axis=0)
    return {
        "low": low, "high": high, "median": median,
        "mean": filled.mean(axis=0), "std": np.where(std > 1e-6, std, 1.0),
    }


def scale_sensors(sensors, stats):
    x = expand_sensors(sensors)
    x = np.where(np.isnan(x), stats["median"], np.clip(x, stats["low"], stats["high"]))
    return (x - stats["mean"]) / stats["std"]


def hour_gaps(hours, target_hour):
    """Hours from each record to the next one; the last is up to the target."""
    return np.diff(np.concatenate([hours, target_hour[:, None]], axis=1), axis=1)


def sequence_inputs(pm, sensors, hours, target_hour, stats):
    """BI-LSTM input: (windows, 24 steps, channels)."""
    scale = window_scale(pm)[:, None]
    gaps = np.log1p(np.clip(hour_gaps(hours, target_hour), 0, 24 * 30))

    target_time = np.concatenate(
        [cyclic(target_hour % 24, 24), cyclic(target_hour % HOURS_PER_YEAR, HOURS_PER_YEAR)],
        axis=1,
    )
    target_time = np.repeat(target_time[:, None, :], SEQ_LEN, axis=1)

    return np.concatenate([
        ((pm - pm[:, -1:]) / scale)[..., None],
        (np.log1p(pm) / 5)[..., None],
        gaps[..., None],
        cyclic(hours % 24, 24),
        target_time,
        scale_sensors(sensors, stats),
    ], axis=-1).astype(np.float32)


def tabular_inputs(pm, sensors, hours, target_hour, stats):
    """GA-KELM input: one row of summary features per window."""
    scale = window_scale(pm)
    last = pm[:, -1]
    gaps = hour_gaps(hours, target_hour)

    def relative(value):
        return (value - last) / scale

    pm10 = sensors[:, :, PM10]
    pm10_change = np.nan_to_num((pm10[:, -1] - pm10[:, -2]) / scale)

    return np.column_stack([
        *[relative(pm[:, -k]) for k in (2, 3, 4, 6, 12, 23, 24)],
        # How PM2.5 moved at this time yesterday
        (pm[:, -23] - pm[:, -24]) / scale,
        relative(pm[:, -3:].mean(axis=1)),
        relative(pm.mean(axis=1)),
        relative(np.median(pm[:, -6:], axis=1)),
        pm.std(axis=1) / scale,
        np.log1p(last), np.log1p(pm.mean(axis=1)),
        np.clip(pm10_change, -5, 5),
        np.log1p(np.clip(gaps[:, -1], 0, 24 * 30)),
        np.log1p(np.clip(gaps[:, :-1].sum(axis=1), 0, 24 * 60)),
        cyclic(target_hour % 24, 24), cyclic(target_hour % 24, 12),
        cyclic(target_hour % HOURS_PER_YEAR, HOURS_PER_YEAR),
        scale_sensors(sensors[:, -1], stats),
    ])


def to_pm25(output, pm):
    """Turn a model's scaled change back into a PM2.5 value."""
    return np.maximum(pm[:, -1] + output * window_scale(pm), 0)


# ================= GA-KELM =================

def rbf_kernel(a, b, gamma):
    squared = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    return np.exp(-gamma * np.maximum(squared, 0))


class KELM:
    """Reduced Kernel Extreme Learning Machine with an RBF kernel."""

    def __init__(self, arrays):
        self.arrays = arrays

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            return cls({key: data[key] for key in data.files})

    def save(self, path):
        np.savez_compressed(path, **self.arrays)

    @property
    def stats(self):
        return {k[6:]: v for k, v in self.arrays.items() if k.startswith("stats_")}

    def predict(self, pm, sensors, hours, target_hour, chunk=4096):
        a = self.arrays
        x = tabular_inputs(pm, sensors, hours, target_hour, self.stats)
        x = np.clip((x - a["mean"]) / a["std"], -8, 8).astype(np.float32)
        gamma = float(a["gamma"])
        output = np.concatenate([
            rbf_kernel(x[i:i + chunk], a["x_train"], gamma) @ a["alpha"]
            for i in range(0, len(x), chunk)
        ])
        return to_pm25(output + float(a["bias"]), pm)


# ================= BI-LSTM =================

class BiLSTM(nn.Module):

    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, bidirectional=True, dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2, 32), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(32, 1),
        )
        # Start from "no change", i.e. the persistence forecast
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        # Last layer's final state in each direction: both have read all 24 steps
        return self.head(torch.cat([hidden[-2], hidden[-1]], dim=1)).squeeze(1)


class BiLSTMForecaster:

    def __init__(self, model, stats):
        self.model = model.eval()
        self.stats = stats

    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = BiLSTM(**saved["config"])
        model.load_state_dict(saved["state"])
        return cls(model, {k: v.numpy() for k, v in saved["stats"].items()})

    def save(self, path, config):
        torch.save({
            "config": config,
            "state": self.model.state_dict(),
            "stats": {k: torch.tensor(v) for k, v in self.stats.items()},
        }, path)

    def predict(self, pm, sensors, hours, target_hour, chunk=4096):
        outputs = []
        with torch.no_grad():
            for i in range(0, len(pm), chunk):
                s = slice(i, i + chunk)
                x = sequence_inputs(pm[s], sensors[s], hours[s], target_hour[s], self.stats)
                outputs.append(self.model(torch.from_numpy(x)).numpy())
        return to_pm25(np.concatenate(outputs), pm)


# ================= HYBRID =================

class HybridForecaster:
    """Weighted average of GA-KELM and BI-LSTM; weights come from tune_hybrid.py."""

    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.kelm = KELM.load(model_dir / "ga_kelm_v3.npz")
        self.bilstm = BiLSTMForecaster.load(model_dir / "bilstm_v3.pth")
        self.weights = json.loads((model_dir / "hybrid_weights_v3.json").read_text())

    def predict(self, pm, sensors, hours, target_hour):
        inputs = (pm, sensors, hours, target_hour)
        kelm, bilstm = self.kelm.predict(*inputs), self.bilstm.predict(*inputs)
        hybrid = self.weights["ga_kelm"] * kelm + self.weights["bilstm"] * bilstm
        return {"ga_kelm": kelm, "bilstm": bilstm, "hybrid": hybrid}
