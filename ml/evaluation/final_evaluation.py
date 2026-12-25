
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)
)))

EVALUATION_DIR = os.path.join(BASE_DIR, "ml", "evaluation")

INPUT_FILE = os.path.join(
    EVALUATION_DIR, "hybrid_predictions.csv"
)

OUTPUT_FILE = os.path.join(
    EVALUATION_DIR, "final_model_comparison.csv"
)

# Load predictions
print("\nAIRGUARD - FINAL MODEL EVALUATION")

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Prediction file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

# Model prediction columns
actual = df["Actual_PM2.5"]

models = {
    "GA-KELM": "GA_KELM_Prediction",
    "BI-LSTM": "BI_LSTM_Prediction",
    "Hybrid GA-KELM + BI-LSTM": "Hybrid_Prediction"
}

results = []

for model_name, prediction_column in models.items():

    predicted = df[prediction_column]

    # Remove invalid values
    valid = actual.notna() & predicted.notna()

    y_true = actual[valid]
    y_pred = predicted[valid]

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    results.append({
        "Model": model_name,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2 Score": r2
    })

# Create comparison table
results_df = pd.DataFrame(results)

print("\n========== FINAL COMPARISON ==========")
print(results_df.to_string(index=False))
print("======================================")

# Save results
results_df.to_csv(OUTPUT_FILE, index=False)

print(f"\nComparison saved: {OUTPUT_FILE}")

# Best models by metrics
best_rmse = results_df.loc[results_df["RMSE"].idxmin()]
best_mae = results_df.loc[results_df["MAE"].idxmin()]
best_r2 = results_df.loc[results_df["R2 Score"].idxmax()]

print("\nBEST MODEL RESULTS")
print("Best RMSE:", best_rmse["Model"])
print("Best MAE :", best_mae["Model"])
print("Best R2  :", best_r2["Model"])

# Plot 1: Actual vs Predicted (first 200 records)
plt.figure(figsize=(12, 6))

sample = df.head(200)

plt.plot(
    sample["Actual_PM2.5"].values,
    label="Actual PM2.5"
)

for model_name, prediction_column in models.items():
    plt.plot(
        sample[prediction_column].values,
        label=model_name,
        alpha=0.8
    )

plt.title("AirGuard - Actual vs Predicted PM2.5")
plt.xlabel("Test Samples")
plt.ylabel("PM2.5")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(EVALUATION_DIR, "actual_vs_predicted.png")
)
plt.close()

# Plot 2: RMSE comparison
plt.figure(figsize=(9, 5))

plt.bar(
    results_df["Model"],
    results_df["RMSE"]
)

plt.title("RMSE Comparison of AirGuard Models")
plt.xlabel("Models")
plt.ylabel("RMSE")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    os.path.join(EVALUATION_DIR, "rmse_comparison.png")
)
plt.close()

print("\nGraphs saved successfully!")
print("Final evaluation completed!")
