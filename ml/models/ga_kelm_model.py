
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split

# ==========================================
# PATHS AND CONFIGURATION
# ==========================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

TRAIN_FILE = os.path.join(
    BASE_DIR, "dataset", "processed", "train_data.csv"
)

TEST_FILE = os.path.join(
    BASE_DIR, "dataset", "processed", "test_data.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "ml", "saved_models")
MODEL_PATH = os.path.join(MODEL_DIR, "ga_kelm_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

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

CHUNK_SIZE = 50000

# Kernel training is quadratic in sample count.
# Keep this small on an 8 GB RAM laptop.
MAX_TRAIN_SAMPLES = 2500
MAX_TEST_SAMPLES = 1000

POPULATION_SIZE = 8
GENERATIONS = 5
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)


# ==========================================
# LOAD DATA SAMPLE
# ==========================================

def load_sample(file_path, max_samples):

    print("\nLoading dataset:", file_path)

    samples = []
    collected = 0

    columns = FEATURES + [TARGET]

    for chunk in pd.read_csv(
        file_path,
        usecols=columns,
        chunksize=CHUNK_SIZE,
        low_memory=False,
        on_bad_lines="skip"
    ):

        X = chunk[FEATURES].apply(
            pd.to_numeric, errors="coerce"
        )

        X = X.replace([np.inf, -np.inf], np.nan)

        y = pd.to_numeric(
            chunk[TARGET], errors="coerce"
        )

        valid = y.notna() & np.isfinite(y)

        X = X.loc[valid]
        y = y.loc[valid]

        if len(y) == 0:
            continue

        remaining = max_samples - collected

        if remaining <= 0:
            break

        take = min(remaining, len(y))

        sampled = X.sample(
            n=take,
            random_state=RANDOM_SEED + collected
        )

        samples.append(
            pd.concat(
                [sampled, y.loc[sampled.index].rename(TARGET)],
                axis=1
            )
        )

        collected += take

        if collected >= max_samples:
            break

    if not samples:
        raise ValueError("No valid data found.")

    data = pd.concat(samples, ignore_index=True)

    print("Samples loaded:", len(data))

    return data


# ==========================================
# PREPROCESSING
# ==========================================

def preprocess_data(train_data, test_data):

    print("\nPreprocessing data...")

    X_train = train_data[FEATURES]
    y_train = train_data[TARGET].to_numpy()

    X_test = test_data[FEATURES]
    y_test = test_data[TARGET].to_numpy()

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return (
        X_train, y_train,
        X_test, y_test,
        imputer, scaler
    )


# ==========================================
# KERNEL EXTREME LEARNING MACHINE
# ==========================================

def train_kelm(X, y, C, gamma):

    K = rbf_kernel(
        X,
        X,
        gamma=gamma
    )

    identity = np.eye(len(X))

    alpha = np.linalg.solve(
        K + (identity / C),
        y
    )

    return alpha


def predict_kelm(X_train, X_test, alpha, gamma):

    K_test = rbf_kernel(
        X_test,
        X_train,
        gamma=gamma
    )

    return K_test @ alpha


# ==========================================
# GENETIC ALGORITHM
# ==========================================

def fitness_function(individual, X, y, X_val, y_val):

    C, gamma = individual

    try:

        alpha = train_kelm(
            X, y, C, gamma
        )

        predictions = predict_kelm(
            X, X_val, alpha, gamma
        )

        rmse = np.sqrt(
            mean_squared_error(y_val, predictions)
        )

        if not np.isfinite(rmse):
            return float("inf")

        return rmse

    except (np.linalg.LinAlgError, ValueError):
        return float("inf")


def genetic_algorithm(X, y):

    print("\nStarting Genetic Algorithm...")

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_SEED
    )

    # Individual = [C, gamma]
    population = [
        [
            10 ** rng.uniform(-1, 3),
            10 ** rng.uniform(-4, 0)
        ]
        for _ in range(POPULATION_SIZE)
    ]

    best_individual = None
    best_fitness = float("inf")

    for generation in range(GENERATIONS):

        fitness_values = []

        for individual in population:

            fitness = fitness_function(
                individual,
                X_train,
                y_train,
                X_val,
                y_val
            )

            fitness_values.append(fitness)

            if fitness < best_fitness:
                best_fitness = fitness
                best_individual = individual.copy()

        print(
            f"Generation {generation + 1}/{GENERATIONS} | "
            f"Best RMSE: {best_fitness:.4f}"
        )

        # Elitism: retain the best candidate
        new_population = [best_individual.copy()]

        while len(new_population) < POPULATION_SIZE:

            parent1 = population[
                int(rng.integers(POPULATION_SIZE))
            ]

            parent2 = population[
                int(rng.integers(POPULATION_SIZE))
            ]

            # Crossover in logarithmic space
            child = [
                10 ** (
                    (np.log10(parent1[0]) +
                     np.log10(parent2[0])) / 2
                ),
                10 ** (
                    (np.log10(parent1[1]) +
                     np.log10(parent2[1])) / 2
                )
            ]

            # Mutation
            if rng.random() < 0.30:

                child[0] *= 10 ** rng.normal(0, 0.5)
                child[1] *= 10 ** rng.normal(0, 0.5)

            child[0] = np.clip(child[0], 0.1, 1000)
            child[1] = np.clip(child[1], 0.0001, 1)

            new_population.append(child)

        population = new_population

    print("\nGA Optimization Completed")

    print("Best C:", best_individual[0])
    print("Best Gamma:", best_individual[1])
    print("Best Validation RMSE:", best_fitness)

    return best_individual


# ==========================================
# MAIN PIPELINE
# ==========================================

if __name__ == "__main__":

    print("===================================")
    print(" AIRGUARD - GA-KELM MODEL")
    print("===================================")

    train_data = load_sample(
        TRAIN_FILE,
        MAX_TRAIN_SAMPLES
    )

    test_data = load_sample(
        TEST_FILE,
        MAX_TEST_SAMPLES
    )

    (
        X_train, y_train,
        X_test, y_test,
        imputer, scaler
    ) = preprocess_data(
        train_data,
        test_data
    )

    # Optimize KELM parameters using GA
    best_C, best_gamma = genetic_algorithm(
        X_train,
        y_train
    )

    print("\nTraining final KELM model...")

    alpha = train_kelm(
        X_train,
        y_train,
        best_C,
        best_gamma
    )

    predictions = predict_kelm(
        X_train,
        X_test,
        alpha,
        best_gamma
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    print("\n========== GA-KELM RESULTS ==========")
    print("MSE :", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("MAE :", round(mae, 4))
    print("====================================")

    model = {
        "alpha": alpha,
        "X_train": X_train,
        "C": best_C,
        "gamma": best_gamma,
        "imputer": imputer,
        "scaler": scaler,
        "features": FEATURES,
        "target": TARGET
    }

    joblib.dump(model, MODEL_PATH)

    print("\nModel saved:", MODEL_PATH)

    results_path = os.path.join(
        BASE_DIR,
        "ml",
        "evaluation",
        "ga_kelm_results.csv"
    )

    os.makedirs(
        os.path.dirname(results_path),
        exist_ok=True
    )

    pd.DataFrame([{
        "Model": "GA-KELM",
        "C": best_C,
        "Gamma": best_gamma,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae
    }]).to_csv(
        results_path,
        index=False
    )

    print("Results saved:", results_path)
    print("\nGA-KELM pipeline completed!")
