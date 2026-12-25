"""Choose the GA-KELM / BI-LSTM mix on validation rows (never on test rows)."""

import json

import numpy as np

from data import MODEL_DIR, Dataset, metrics
from forecaster import KELM, BiLSTMForecaster


def main():
    data = Dataset()
    # A larger, different sample from the one used to pick each model
    inputs, actual = data.windows(data.rows("val", per_station=120, seed=7))
    baseline = metrics(actual, inputs[0][:, -1])
    kelm = KELM.load(MODEL_DIR / "ga_kelm_v3.npz").predict(*inputs)
    bilstm = BiLSTMForecaster.load(MODEL_DIR / "bilstm_v3.pth").predict(*inputs)

    def score(weight):
        """RMSE and MAE count equally, each relative to the last-reading baseline."""
        result = metrics(actual, weight * kelm + (1 - weight) * bilstm)
        return (result["RMSE"] / baseline["RMSE"] + result["MAE"] / baseline["MAE"]) / 2

    weight = float(min(np.linspace(0, 1, 101), key=score))
    for name, predicted in (
        ("Last reading", inputs[0][:, -1]), ("GA-KELM", kelm), ("BI-LSTM", bilstm),
        ("Hybrid", weight * kelm + (1 - weight) * bilstm),
    ):
        result = metrics(actual, predicted)
        print(f"{name:13s} RMSE {result['RMSE']:.3f}  MAE {result['MAE']:.3f}")

    weights = {"ga_kelm": round(weight, 2), "bilstm": round(1 - weight, 2)}
    (MODEL_DIR / "hybrid_weights_v3.json").write_text(json.dumps(weights, indent=2) + "\n")
    print("Weights:", weights, "from", len(actual), "validation rows")


if __name__ == "__main__":
    main()
