"""Data access for training: a compact cache of india_features.csv.

Run directly once to build the cache:  python ml/forecasting/data.py
The train/validation/test split is the same one split_dataset.py and
create_validation_split.py make: per station and in time order (64/16/20%).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "ml_service"))

from forecaster import SENSORS, SEQ_LEN  # noqa: E402

SOURCE = ROOT / "dataset" / "processed" / "india_features.csv"
CACHE = ROOT / "dataset" / "processed" / "forecast_cache"
MODEL_DIR = ROOT / "ml" / "saved_models"
RESULT_DIR = ROOT / "ml" / "evaluation"
TARGET = "PM2.5 (ug/m3)"


def build_cache():
    import pyarrow as pa
    import pyarrow.csv as pc

    CACHE.mkdir(exist_ok=True)
    columns = [TARGET] + SENSORS
    types = {c: pa.float32() for c in columns}
    types.update({"From Date": pa.timestamp("s"), "Station": pa.string()})

    reader = pc.open_csv(
        SOURCE,
        read_options=pc.ReadOptions(block_size=32 << 20),
        convert_options=pc.ConvertOptions(
            include_columns=["From Date", "Station"] + columns, column_types=types
        ),
    )

    stations, counts, hours = [], [], []
    rows = 0
    with open(CACHE / "values.f32", "wb") as out:
        for batch in reader:
            values = np.column_stack([
                batch.column(c).to_numpy(zero_copy_only=False) for c in columns
            ]).astype(np.float32)
            values.tofile(out)

            seconds = batch.column("From Date").cast(pa.int64()).to_numpy()
            hours.append((seconds // 3600).astype(np.int64))

            # Rows are sorted by station, so runs of equal names are stations
            names = batch.column("Station").to_numpy(zero_copy_only=False)
            starts = np.flatnonzero(np.r_[True, names[1:] != names[:-1]])
            for a, b in zip(starts, np.r_[starts[1:], len(names)]):
                if stations and stations[-1] == names[a]:
                    counts[-1] += int(b - a)
                else:
                    stations.append(str(names[a]))
                    counts.append(int(b - a))
            rows += len(names)

    if len(set(stations)) != len(stations):
        raise ValueError("Rows are not grouped by station")

    np.save(CACHE / "hours.npy", np.concatenate(hours))
    (CACHE / "stations.json").write_text(json.dumps({"names": stations, "counts": counts}))
    print("Rows:", rows, "Stations:", len(stations))


class Dataset:

    def __init__(self):
        info = json.loads((CACHE / "stations.json").read_text())
        self.stations = info["names"]
        counts = np.array(info["counts"])
        self.starts = np.r_[0, np.cumsum(counts)[:-1]]
        self.ends = self.starts + counts
        self.values = np.memmap(
            CACHE / "values.f32", np.float32, "r", shape=(counts.sum(), 1 + len(SENSORS))
        )
        self.hours = np.load(CACHE / "hours.npy")

        train_and_val = (counts * 0.8).astype(int)
        self.test_start = self.starts + train_and_val
        self.val_start = self.starts + (train_and_val * 0.8).astype(int)

    def rows(self, part, per_station=None, seed=42, stations=None):
        """Target row numbers of one split, optionally a random sample of each station."""
        rng = np.random.default_rng(seed)
        low, high = {
            "train": (self.starts, self.val_start),
            "val": (self.val_start, self.test_start),
            "test": (self.test_start, self.ends),
        }[part]

        chosen = []
        for i, name in enumerate(self.stations):
            if stations is not None and name not in stations:
                continue
            # A target needs 24 earlier records from its own station
            rows = np.arange(max(low[i], self.starts[i] + SEQ_LEN), high[i])
            if per_station and len(rows) > per_station:
                rows = np.sort(rng.choice(rows, per_station, replace=False))
            chosen.append(rows)
        return np.concatenate(chosen)

    def station_of(self, rows):
        return np.array(self.stations)[np.searchsorted(self.ends, rows, side="right")]

    def windows(self, rows):
        """(pm, sensors, hours, target_hour) and the true value for target rows."""
        index = rows[:, None] + np.arange(-SEQ_LEN, 0)
        block = np.asarray(self.values[index], dtype=np.float64)
        inputs = (
            np.maximum(block[:, :, 0], 0), block[:, :, 1:],
            self.hours[index], self.hours[rows],
        )
        return inputs, np.asarray(self.values[rows, 0], dtype=np.float64)


def metrics(actual, predicted):
    error = np.asarray(actual) - np.asarray(predicted)
    mse = float((error ** 2).mean())
    return {
        "MSE": mse,
        "RMSE": mse ** 0.5,
        "MAE": float(np.abs(error).mean()),
        "R2": 1 - mse / float(np.var(actual)),
    }


if __name__ == "__main__":
    build_cache()
