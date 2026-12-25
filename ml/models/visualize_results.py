
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_PATH = os.path.join(
    BASE_DIR, "ml/evaluation/final_hybrid_test_results.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "ml/evaluation/visualizations"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH).dropna()

actual = df["Actual_PM2.5"].values

models = {
    "GA-KELM": df["GA_KELM_Prediction"].values,
    "BI-LSTM": df["BI_LSTM_Prediction"].values,
    "Hybrid": df["Hybrid_Prediction"].values
}

# 1. Metrics comparison
metrics = []

for name, prediction in models.items():
    mse = mean_squared_error(actual, prediction)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, prediction)
    r2 = r2_score(actual, prediction)

    metrics.append({
        "Model": name,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    })

metrics_df = pd.DataFrame(metrics)
metrics_df.to_csv(
    os.path.join(OUTPUT_DIR, "model_metrics.csv"),
    index=False
)

# 2. RMSE comparison
plt.figure(figsize=(9, 5))
plt.bar(metrics_df["Model"], metrics_df["RMSE"])
plt.title("RMSE Comparison of Models")
plt.ylabel("RMSE")
plt.xlabel("Model")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "rmse_comparison.png"), dpi=300)
plt.close()

# 3. Actual vs Predicted (first 300 records)
limit = min(300, len(df))

plt.figure(figsize=(13, 5))
plt.plot(actual[:limit], label="Actual", linewidth=2)

for name, prediction in models.items():
    plt.plot(prediction[:limit], label=name, alpha=0.8)

plt.title("Actual vs Predicted PM2.5")
plt.xlabel("Test Record")
plt.ylabel("PM2.5 (ug/m3)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"), dpi=300)
plt.close()

# 4. Hybrid prediction scatter plot
plt.figure(figsize=(7, 7))
plt.scatter(actual, models["Hybrid"], alpha=0.25, s=8)

minimum = min(actual.min(), models["Hybrid"].min())
maximum = max(actual.max(), models["Hybrid"].max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title("Actual vs Hybrid Predicted PM2.5")
plt.xlabel("Actual PM2.5")
plt.ylabel("Predicted PM2.5")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "hybrid_scatter.png"), dpi=300)
plt.close()

# 5. Hybrid residual distribution
residuals = actual - models["Hybrid"]

plt.figure(figsize=(9, 5))
plt.hist(residuals, bins=50)
plt.title("Hybrid Prediction Error Distribution")
plt.xlabel("Actual - Predicted PM2.5")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "hybrid_error_distribution.png"), dpi=300)
plt.close()

# Final report
print("\n========== MODEL METRICS ==========")
print(metrics_df.round(4).to_string(index=False))

print("\nTest Records:", len(df))
print("\nSaved all visualizations to:")
print(OUTPUT_DIR)
