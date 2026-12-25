
import os
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

# --------------------------------------------------
# PATHS
# --------------------------------------------------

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
MODEL_PATH = os.path.join(MODEL_DIR, "elm_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

# --------------------------------------------------
# FEATURES AND TARGET
# --------------------------------------------------

FEATURES = [
    "PM10 (ug/m3)",
    "NO (ug/m3)",
    "NO2 (ug/m3)",
    "NOx (ppb)",
    "NH3 (ug/m3)",
    "SO2 (ug/m3)",
    "CO (mg/m3)",
    "Ozone (ug/m3)",
    "Temp (degree C)",
    "RH (%)",
    "WS (m/s)",
    "WD (deg)",
    "SR (W/mt2)",
    "VWS (m/s)",
    "RF (mm)",
    "AT (degree C)",
    "Hour",
    "Day",
    "Month",
    "DayOfWeek",
    "PM2.5_Lag1",
    "PM2.5_Lag2",
    "PM2.5_Lag3",
    "PM2.5_Lag24",
    "PM2.5_Rolling24"
]

TARGET = "PM2.5 (ug/m3)"

HIDDEN_NODES = 128
BATCH_SIZE = 50000
SAMPLE_PER_CHUNK = 500
RANDOM_SEED = 42
RIDGE = 1e-5

rng = np.random.default_rng(RANDOM_SEED)


# --------------------------------------------------
# CSV READER
# --------------------------------------------------

def read_csv_chunks(file_path, columns):

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    return pd.read_csv(
        file_path,
        usecols=columns,
        chunksize=BATCH_SIZE,
        low_memory=False,
        on_bad_lines="skip",
        encoding="utf-8",
        encoding_errors="replace"
    )


# --------------------------------------------------
# DATA CLEANING
# --------------------------------------------------

def clean_features(data):

    data = data.reindex(columns=FEATURES)

    data = data.apply(
        pd.to_numeric,
        errors="coerce"
    )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return data


# --------------------------------------------------
# STEP 1: FIT IMPUTER AND SCALER
# --------------------------------------------------

def prepare_preprocessing():

    print("\nSTEP 1: Preparing data preprocessing...")

    sample_chunks = []
    total_samples = 0

    for chunk_number, chunk in enumerate(
        read_csv_chunks(TRAIN_FILE, FEATURES), start=1
    ):

        chunk = clean_features(chunk)

        if len(chunk) == 0:
            continue

        sample_size = min(
            SAMPLE_PER_CHUNK,
            len(chunk)
        )

        sample = chunk.sample(
            n=sample_size,
            random_state=RANDOM_SEED + chunk_number
        )

        sample_chunks.append(sample)
        total_samples += len(sample)

        if chunk_number % 20 == 0:
            print(
                f"Processed chunks: {chunk_number} | "
                f"Samples collected: {total_samples}"
            )

    if not sample_chunks:
        raise ValueError(
            "No usable training data found."
        )

    sample_data = pd.concat(
        sample_chunks,
        ignore_index=True
    )

    print("Total preprocessing samples:", len(sample_data))

    # Missing values handling
    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    sample_imputed = imputer.fit_transform(sample_data)

    # Feature scaling
    scaler = StandardScaler()

    scaler.fit(sample_imputed)

    print("Imputer fitted successfully.")
    print("Scaler fitted successfully.")

    return imputer, scaler


# --------------------------------------------------
# STEP 2: TRAIN ACTUAL ELM MODEL
# --------------------------------------------------

def train_elm(imputer, scaler):

    print("\nSTEP 2: Training ELM model...")

    input_nodes = len(FEATURES)

    # Random input weights and biases
    np.random.seed(RANDOM_SEED)

    input_weights = np.random.uniform(
        -1, 1,
        size=(input_nodes, HIDDEN_NODES)
    )

    biases = np.random.uniform(
        -1, 1,
        size=(HIDDEN_NODES,)
    )

    # Accumulate matrices for analytical output weights
    A = np.zeros(
        (HIDDEN_NODES, HIDDEN_NODES),
        dtype=np.float64
    )

    B = np.zeros(
        (HIDDEN_NODES, 1),
        dtype=np.float64
    )

    total_rows = 0

    required_columns = FEATURES + [TARGET]

    for chunk_number, chunk in enumerate(
        read_csv_chunks(TRAIN_FILE, required_columns),
        start=1
    ):

        X = clean_features(chunk)

        y = pd.to_numeric(
            chunk[TARGET],
            errors="coerce"
        )

        valid = y.notna() & np.isfinite(y)

        if not valid.any():
            continue

        X = X.loc[valid]
        y = y.loc[valid]

        X = imputer.transform(X)
        X = scaler.transform(X)

        y = y.to_numpy(
            dtype=np.float64
        ).reshape(-1, 1)

        # ELM hidden layer
        H = np.tanh(
            np.dot(X, input_weights) + biases
        )

        # Accumulate H.T * H and H.T * Y
        A += H.T @ H
        B += H.T @ y

        total_rows += len(y)

        if chunk_number % 10 == 0:
            print(
                f"Training chunks: {chunk_number} | "
                f"Rows processed: {total_rows:,}"
            )

    if total_rows == 0:
        raise ValueError(
            "No valid target values found in training data."
        )

    print("\nCalculating ELM output weights...")

    # Ridge regularization for numerical stability
    regularized_A = A + RIDGE * np.eye(HIDDEN_NODES)

    beta = np.linalg.solve(
        regularized_A,
        B
    )

    print("ELM training completed.")
    print("Training rows:", f"{total_rows:,}")

    model = {
        "input_weights": input_weights,
        "biases": biases,
        "beta": beta,
        "imputer": imputer,
        "scaler": scaler,
        "features": FEATURES,
        "target": TARGET,
        "hidden_nodes": HIDDEN_NODES
    }

    joblib.dump(model, MODEL_PATH)

    print("\nModel saved at:")
    print(MODEL_PATH)

    return model


# --------------------------------------------------
# STEP 3: EVALUATE ELM MODEL
# --------------------------------------------------

def evaluate_elm(model):

    print("\nSTEP 3: Evaluating ELM model...")

    input_weights = model["input_weights"]
    biases = model["biases"]
    beta = model["beta"]

    imputer = model["imputer"]
    scaler = model["scaler"]

    total_squared_error = 0.0
    total_absolute_error = 0.0
    total_rows = 0

    required_columns = FEATURES + [TARGET]

    for chunk_number, chunk in enumerate(
        read_csv_chunks(TEST_FILE, required_columns),
        start=1
    ):

        X = clean_features(chunk)

        y = pd.to_numeric(
            chunk[TARGET],
            errors="coerce"
        )

        valid = y.notna() & np.isfinite(y)

        if not valid.any():
            continue

        X = X.loc[valid]
        y = y.loc[valid].to_numpy(
            dtype=np.float64
        )

        X = imputer.transform(X)
        X = scaler.transform(X)

        H = np.tanh(
            np.dot(X, input_weights) + biases
        )

        predictions = (H @ beta).flatten()

        errors = y - predictions

        total_squared_error += np.sum(errors ** 2)
        total_absolute_error += np.sum(np.abs(errors))

        total_rows += len(y)

        if chunk_number % 10 == 0:
            print(
                f"Evaluation chunks: {chunk_number} | "
                f"Rows evaluated: {total_rows:,}"
            )

    if total_rows == 0:
        raise ValueError(
            "No valid test records found."
        )

    mse = total_squared_error / total_rows
    rmse = np.sqrt(mse)
    mae = total_absolute_error / total_rows

    print("\n========== ELM RESULTS ==========")
    print("Test records:", f"{total_rows:,}")
    print("MSE :", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("MAE :", round(mae, 4))
    print("=================================")

    results = {
        "Model": "ELM",
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "Test Records": total_rows
    }

    results_path = os.path.join(
        BASE_DIR,
        "ml",
        "evaluation",
        "elm_results.csv"
    )

    os.makedirs(
        os.path.dirname(results_path),
        exist_ok=True
    )

    pd.DataFrame([results]).to_csv(
        results_path,
        index=False
    )

    print("\nResults saved at:")
    print(results_path)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    print("===================================")
    print(" AIRGUARD - ELM MODEL TRAINING")
    print("===================================")

    print("\nTraining file:", TRAIN_FILE)
    print("Testing file :", TEST_FILE)

    imputer, scaler = prepare_preprocessing()

    model = train_elm(
        imputer,
        scaler
    )

    evaluate_elm(model)

    print("\nELM pipeline completed successfully!")
