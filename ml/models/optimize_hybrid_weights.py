
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "ml/evaluation/common_validation_predictions.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "ml/saved_models/hybrid_weights.json"
)


def calculate_metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)

    return mse, rmse, mae


def main():

    print("Loading common validation predictions...")

    df = pd.read_csv(DATA_PATH).dropna()

    actual = df["Actual_PM2.5"].values
    ga_pred = df["GA_KELM_Prediction"].values
    lstm_pred = df["BI_LSTM_Prediction"].values

    best_rmse = float("inf")
    best_ga_weight = 0
    best_lstm_weight = 1
    best_prediction = None

    print("\nOptimizing Hybrid weights...")

    for ga_weight in np.arange(0, 1.001, 0.001):

        lstm_weight = 1 - ga_weight

        hybrid_pred = (
            ga_weight * ga_pred
            + lstm_weight * lstm_pred
        )

        rmse = np.sqrt(
            mean_squared_error(actual, hybrid_pred)
        )

        if rmse < best_rmse:
            best_rmse = rmse
            best_ga_weight = ga_weight
            best_lstm_weight = lstm_weight
            best_prediction = hybrid_pred.copy()

    # Individual model metrics
    ga_metrics = calculate_metrics(actual, ga_pred)
    lstm_metrics = calculate_metrics(actual, lstm_pred)
    hybrid_metrics = calculate_metrics(actual, best_prediction)

    print("\n========== VALIDATION COMPARISON ==========")

    print(
        f"GA-KELM   | MSE: {ga_metrics[0]:.4f} "
        f"| RMSE: {ga_metrics[1]:.4f} "
        f"| MAE: {ga_metrics[2]:.4f}"
    )

    print(
        f"BI-LSTM   | MSE: {lstm_metrics[0]:.4f} "
        f"| RMSE: {lstm_metrics[1]:.4f} "
        f"| MAE: {lstm_metrics[2]:.4f}"
    )

    print(
        f"HYBRID    | MSE: {hybrid_metrics[0]:.4f} "
        f"| RMSE: {hybrid_metrics[1]:.4f} "
        f"| MAE: {hybrid_metrics[2]:.4f}"
    )

    print("\n========== OPTIMAL WEIGHTS ==========")
    print(f"GA-KELM Weight : {best_ga_weight:.3f}")
    print(f"BI-LSTM Weight : {best_lstm_weight:.3f}")
    print(f"Hybrid RMSE    : {best_rmse:.4f}")

    weights = {
        "ga_kelm_weight": float(best_ga_weight),
        "bilstm_weight": float(best_lstm_weight),
        "validation_rmse": float(best_rmse),
        "validation_records": int(len(df))
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    with open(OUTPUT_PATH, "w") as file:
        json.dump(weights, file, indent=4)

    print("\nWeights saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
