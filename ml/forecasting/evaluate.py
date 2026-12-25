"""Final test. Writes ml/evaluation/forecast_metrics.json, the source for the app and docs.

same_rows : the 39,056 test rows (20 AP/AR/AS stations) the old models were scored on
all_india : up to 1,000 random test rows from every station
"""

import json

import joblib
import numpy as np
import pandas as pd

from data import CACHE, MODEL_DIR, RESULT_DIR, ROOT, Dataset, metrics
from forecaster import HybridForecaster, tabular_inputs, to_pm25

OLD_RESULTS = RESULT_DIR / "final_hybrid_test_results.csv"


def predict_all(data, rows, hybrid, boosting, chunk=20000):
    parts = []
    for i in range(0, len(rows), chunk):
        inputs, actual = data.windows(rows[i:i + chunk])
        new = hybrid.predict(*inputs)
        x = tabular_inputs(*inputs, boosting["stats"])
        parts.append(pd.DataFrame({
            "actual": actual,
            "gap": inputs[3] - inputs[2][:, -1],
            "Last reading": inputs[0][:, -1],
            "GA-KELM": new["ga_kelm"], "BI-LSTM": new["bilstm"], "Hybrid": new["hybrid"],
            "Gradient boosting": to_pm25(boosting["model"].predict(x), inputs[0]),
        }))
    frame = pd.concat(parts, ignore_index=True)
    frame.insert(0, "station", data.station_of(rows))
    return frame


def table(frame, models):
    return {m: {k: round(v, 4) for k, v in metrics(frame["actual"], frame[m]).items()}
            for m in models}


def show(title, results):
    print(f"\n{title}")
    print(pd.DataFrame(results).T.round(3).to_string())


def main():
    data = Dataset()
    hybrid = HybridForecaster(MODEL_DIR)
    boosting = joblib.load(CACHE / "boosting.pkl")
    models = ["Last reading", "GA-KELM", "BI-LSTM", "Hybrid", "Gradient boosting"]

    # ---------- Same rows as the old models ----------
    old = pd.read_csv(OLD_RESULTS)
    chosen = set(old["Station"])
    rows = np.concatenate([
        np.arange(data.test_start[i], min(data.ends[i], data.test_start[i] + 5000))
        for i, name in enumerate(data.stations) if name in chosen
    ])
    same = predict_all(data, rows, hybrid, boosting)
    if not np.allclose(same["actual"], old["Actual_PM2.5"], atol=0.01):
        raise ValueError("Test rows do not match the old results file")
    for name in ("GA_KELM", "BI_LSTM", "Hybrid"):
        same[f"Old {name.replace('_', '-')}"] = old[f"{name}_Prediction"].to_numpy()
    same_results = table(same, models + ["Old GA-KELM", "Old BI-LSTM", "Old Hybrid"])
    show(f"Same rows as before ({len(same)})", same_results)

    # ---------- All of India ----------
    india = predict_all(data, data.rows("test", per_station=1000), hybrid, boosting)
    india_results = table(india, models)
    show(f"All India ({len(india)} rows, {india['station'].nunique()} stations)", india_results)
    show("All India, exactly one hour ahead", table(india[india["gap"] == 1], models))

    # ---------- By state ----------
    info = pd.read_csv(ROOT / "dataset" / "processed" / "stations_coordinates.csv")
    india["state"] = india["station"].map(info.set_index("file_name")["state"])
    by_state = pd.DataFrame([{
        "State": state, "Stations": group["station"].nunique(), "Rows": len(group),
        **{f"{m} {k}": metrics(group["actual"], group[m])[k]
           for m in ("Last reading", "Hybrid") for k in ("RMSE", "MAE")},
    } for state, group in india.groupby("state")]).round(3)
    by_state.to_csv(RESULT_DIR / "forecast_by_state.csv", index=False)
    print("\n" + by_state.to_string(index=False))
    for k in ("RMSE", "MAE"):
        wins = (by_state[f"Hybrid {k}"] < by_state[f"Last reading {k}"]).sum()
        print(f"Hybrid beats last reading on {k} in {wins} of {len(by_state)} states")

    (RESULT_DIR / "forecast_metrics.json").write_text(json.dumps({
        "weights": hybrid.weights,
        "same_rows": {"rows": len(same), "stations": int(same["station"].nunique()),
                      "models": same_results},
        "all_india": {"rows": len(india), "stations": int(india["station"].nunique()),
                      "models": india_results},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
