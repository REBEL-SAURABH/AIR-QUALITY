"""Gradient boosting on the GA-KELM features. Comparison only; the app never uses it."""

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from data import CACHE, Dataset, metrics
from forecaster import fit_sensor_stats, tabular_inputs, to_pm25, window_scale


def main():
    data = Dataset()
    inputs, actual = data.windows(data.rows("train", per_station=200))
    stats = fit_sensor_stats(inputs[1][::10])
    scale = window_scale(inputs[0])
    y = np.clip((actual - inputs[0][:, -1]) / scale, -3, 3)
    x = tabular_inputs(*inputs, stats).astype(np.float32)
    del inputs

    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
        early_stopping=True, random_state=42,
    ).fit(x, y, sample_weight=scale)

    val, val_actual = data.windows(data.rows("val", per_station=45))
    predicted = to_pm25(model.predict(tabular_inputs(*val, stats)), val[0])
    print("Last reading:", metrics(val_actual, val[0][:, -1]))
    print("Boosting    :", metrics(val_actual, predicted))
    joblib.dump({"model": model, "stats": stats}, CACHE / "boosting.pkl")


if __name__ == "__main__":
    main()
