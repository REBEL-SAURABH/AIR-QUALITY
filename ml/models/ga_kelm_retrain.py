
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import rbf_kernel

# =====================================
# PATHS
# =====================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

TRAIN_FILE = os.path.join(
    BASE_DIR, "dataset", "processed", "model_train_data.csv"
)

VAL_FILE = os.path.join(
    BASE_DIR, "dataset", "processed", "validation_data.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "ml", "saved_models")
RESULT_DIR = os.path.join(BASE_DIR, "ml", "evaluation")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR, "ga_kelm_retrained.pkl"
)

# =====================================
# CONFIGURATION
# =====================================

FEATURES = [
    "PM10 (ug/m3)", "NO (ug/m3)", "NO2 (ug/m3)",
    "NOx (ppb)", "NH3 (ug/m3)", "SO2 (ug/m3)",
    "CO (mg/m3)", "Ozone (ug/m3)", "Temp (degree C)",
    "RH (%)", "WS (m/s)", "WD (deg)", "SR (W/mt2)",
    "VWS (m/s)", "RF (mm)", "AT (degree C)",
    "Hour", "Day", "Month", "DayOfWeek",
    "PM2.5_Lag1", "PM2.5_Lag2", "PM2.5_Lag3",
    "PM2.5_Lag24", "PM2.5_Rolling24"
]

TARGET = "PM2.5 (ug/m3)"

MAX_TRAIN_SAMPLES = 2500
MAX_VAL_SAMPLES = 1000
CHUNK_SIZE = 50000

RANDOM_STATE = 42

# =====================================
# LOAD RANDOM SAMPLES
# =====================================

def load_samples(file_path, max_samples):

    print("\nLoading:", os.path.basename(file_path))

    collected = []
    rng = np.random.default_rng(RANDOM_STATE)

    for chunk in pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        low_memory=False,
        on_bad_lines="skip"
    ):

        # Ensure expected feature columns exist
        chunk = chunk.reindex(
            columns=FEATURES + [TARGET]
        )

        for col in FEATURES + [TARGET]:
            chunk[col] = pd.to_numeric(
                chunk[col], errors="coerce"
            )

        chunk = chunk.replace(
            [np.inf, -np.inf], np.nan
        )

        chunk = chunk.dropna(subset=[TARGET])

        if chunk.empty:
            continue

        collected.append(
            chunk.sample(
                n=min(100, len(chunk)),
                random_state=int(rng.integers(0, 1_000_000))
            )
        )

    if not collected:
        raise ValueError("No valid records found: " + file_path)

    data = pd.concat(collected, ignore_index=True)

    if len(data) > max_samples:
        data = data.sample(
            n=max_samples,
            random_state=RANDOM_STATE
        )

    data = data.reset_index(drop=True)

    print("Samples loaded:", len(data))

    return data


# =====================================
# KELM PREDICTION
# =====================================

def train_kelm(X_train, y_train, C, gamma):

    kernel = rbf_kernel(
        X_train,
        X_train,
        gamma=gamma
    )

    identity = np.eye(len(X_train))

    alpha = np.linalg.solve(
        kernel + identity / C,
        y_train
    )

    return alpha


def predict_kelm(X, X_train, alpha, gamma):

    kernel = rbf_kernel(
        X,
        X_train,
        gamma=gamma
    )

    return (kernel @ alpha).flatten()


# =====================================
# GENETIC ALGORITHM
# =====================================

def genetic_algorithm(X_train, y_train, X_val, y_val):

    population_size = 8
    generations = 5

    rng = np.random.default_rng(RANDOM_STATE)

    # Search in log10 space
    population = rng.uniform(
        low=[-2, -6],
        high=[3, 0],
        size=(population_size, 2)
    )

    def fitness(individual):

        C = 10 ** individual[0]
        gamma = 10 ** individual[1]

        try:
            alpha = train_kelm(
                X_train, y_train, C, gamma
            )

            predictions = predict_kelm(
                X_val, X_train, alpha, gamma
            )

            rmse = np.sqrt(
                mean_squared_error(y_val, predictions)
            )

            return rmse

        except (np.linalg.LinAlgError, ValueError):
            return float("inf")

    best_individual = None
    best_score = float("inf")

    for generation in range(generations):

        scores = np.array([
            fitness(individual)
            for individual in population
        ])

        best_index = np.argmin(scores)

        if scores[best_index] < best_score:
            best_score = scores[best_index]
            best_individual = population[best_index].copy()

        print(
            f"Generation {generation + 1}/{generations}"
            f" | Best Validation RMSE: {best_score:.4f}"
        )

        # Keep the best individual
        new_population = [
            best_individual.copy()
        ]

        # Generate offspring
        while len(new_population) < population_size:

            parent1 = population[
                rng.integers(0, population_size)
            ]

            parent2 = population[
                rng.integers(0, population_size)
            ]

            child = (
                parent1 + parent2
            ) / 2

            if rng.random() < 0.3:
                child += rng.normal(
                    0, 0.3, size=2
                )

            child = np.clip(
                child,
                [-2, -6],
                [3, 0]
            )

            new_population.append(child)

        population = np.array(new_population)

    return (
        10 ** best_individual[0],
        10 ** best_individual[1],
        best_score
    )


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":

    print("\n================================")
    print(" AIRGUARD - GA-KELM RETRAINING")
    print("================================")

    # Load samples
    train_data = load_samples(
        TRAIN_FILE, MAX_TRAIN_SAMPLES
    )

    val_data = load_samples(
        VAL_FILE, MAX_VAL_SAMPLES
    )

    X_train = train_data[FEATURES].to_numpy(
        dtype=np.float64
    )

    y_train = train_data[TARGET].to_numpy(
        dtype=np.float64
    )

    X_val = val_data[FEATURES].to_numpy(
        dtype=np.float64
    )

    y_val = val_data[TARGET].to_numpy(
        dtype=np.float64
    )

    # Preprocessing fitted only on training samples
    print("\nPreprocessing...")

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    scaler = StandardScaler()

    X_train = imputer.fit_transform(X_train)
    X_train = scaler.fit_transform(X_train)

    X_val = imputer.transform(X_val)
    X_val = scaler.transform(X_val)

    # Optimize parameters using validation data
    print("\nStarting Genetic Algorithm...")

    best_C, best_gamma, best_rmse = genetic_algorithm(
        X_train, y_train, X_val, y_val
    )

    print("\nBest C:", best_C)
    print("Best Gamma:", best_gamma)
    print("Best Validation RMSE:", best_rmse)

    # Train final sampled KELM
    print("\nTraining final GA-KELM...")

    alpha = train_kelm(
        X_train,
        y_train,
        best_C,
        best_gamma
    )

    # Save model without overwriting old model
    model = {
        "imputer": imputer,
        "scaler": scaler,
        "X_train": X_train,
        "alpha": alpha,
        "C": best_C,
        "gamma": best_gamma,
        "features": FEATURES
    }

    joblib.dump(model, MODEL_PATH)

    print("\nNew model saved:", MODEL_PATH)

    # Save validation results
    val_predictions = predict_kelm(
        X_val,
        X_train,
        alpha,
        best_gamma
    )

    mse = mean_squared_error(
        y_val, val_predictions
    )

    rmse = np.sqrt(mse)

    mae = np.mean(
        np.abs(y_val - val_predictions)
    )

    results = pd.DataFrame([{
        "Model": "GA-KELM Retrained",
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "Validation Records": len(y_val)
    }])

    results.to_csv(
        os.path.join(
            RESULT_DIR,
            "ga_kelm_retrained_results.csv"
        ),
        index=False
    )

    print("\n========== VALIDATION RESULTS ==========")
    print(results.to_string(index=False))
    print("========================================")

    print("\nGA-KELM retraining completed!")
