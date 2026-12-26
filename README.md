<div align="center">

<img src="frontend/public/favicon.svg" alt="AirGuard logo" width="72">

# AirGuard

**One-hour-ahead PM2.5 forecasts for Indian air-quality stations, using a GA-KELM + BI-LSTM hybrid model**

[Open the live app](https://airguard-india.onrender.com) (free hosting: the first visit can take a minute or two to wake up)

[Results](#results) • [How it works](#how-it-works) • [Run it locally](#run-it-locally) • [Retrain the models](#retrain-the-models) • [Limitations](#limitations)

</div>

![AirGuard dashboard with a forecast for a station in Patna](docs/screenshots/dashboard.png)

PM2.5 is fine dust that can reach deep into the lungs. AirGuard takes the last 24 readings of a monitoring station and forecasts its PM2.5 level for the next hour. The models were trained and tested on samples from a dataset of about 1 crore (10 million) past readings, covering 447 stations in 31 states and union territories.

> [!NOTE]
> AirGuard uses historical data that ends in March 2023. It does not show live air quality or the official AQI.

## Features

- **Forecast:** compare GA-KELM, BI-LSTM and the hybrid for a station
- **India map:** one circle per city, with the latest stored reading of each station
- **Analytics:** recent PM2.5 trend of each station
- **Model performance:** test results shown next to a simple baseline
- **Route planner:** compares driving routes by past PM2.5 readings near them. It suggests places as you type and does not use the AI models

| Model performance | India map |
|---|---|
| ![Model performance page](docs/screenshots/model-performance.png) | ![India map page](docs/screenshots/india-map.png) |

<details>
<summary>Route planner screenshot</summary>

![Route planner page with a Patna to Gaya route](docs/screenshots/route-planner.png)

</details>

## Results

Every model is compared with "last reading", which simply repeats the current value. For a one-hour forecast this is hard to beat, so it is the fair test of whether a model is useful.

| Model | Same 39,056 readings as version 1: RMSE / MAE | All India, 389,945 readings: RMSE / MAE |
|---|---|---|
| Last reading (baseline) | 18.57 / 7.18 | 25.35 / 10.26 |
| GA-KELM | 16.31 / 6.53 | 22.56 / 9.21 |
| BI-LSTM | 15.87 / 6.14 | 22.14 / 8.73 |
| **Hybrid (used in the app)** | **15.81 / 6.17** | **22.07 / 8.73** |
| Gradient boosting (comparison) | 16.22 / 6.55 | 22.20 / 9.10 |
| Version 1 hybrid | 20.60 / 9.21 | not tested |

Errors are in µg/m³; lower is better. The hybrid's R² is 0.876 on the first set and 0.882 on the second.

- Across India, the hybrid's error is 13% (RMSE) and 15% (MAE) lower than the baseline.
- It beats the baseline on MAE in all 31 states and union territories, and on RMSE in 30. The exception is Telangana.
- Most of the hybrid's strength comes from the BI-LSTM. Adding GA-KELM lowers RMSE slightly and leaves MAE about the same.
- Gradient boosting was trained on fewer readings than the BI-LSTM, so its row is a reference, not a strict contest.
- About 2% of the all-India test readings come more than one hour after the previous one, because hours are missing in the data.

![Actual and forecast PM2.5 over the last 168 test readings in Patna](ml/evaluation/plots/one_week.png)

More plots: [error by model](ml/evaluation/plots/model_comparison.png), [error by state](ml/evaluation/plots/error_by_state.png), [actual and forecast values](ml/evaluation/plots/actual_vs_predicted.png).

## How it works

```mermaid
flowchart LR
    U[Browser] --> F[React frontend]
    F --> B[Express API]
    B --> D[(MongoDB)]
    B --> M[FastAPI ML service]
    M --> H[GA-KELM + BI-LSTM]
```

1. The API reads a station's last 24 records from MongoDB and sends them to the ML service.
2. Each model predicts how much PM2.5 will change from the last reading. This works better than predicting the raw value.
3. The hybrid is a weighted average: 17% GA-KELM and 83% BI-LSTM.

**GA-KELM** is a kernel extreme learning machine whose settings are chosen by a genetic algorithm. **BI-LSTM** is a neural network that reads the 24 records in both directions.

Each station's data is split in time order: 64% training, 16% validation and 20% test. The settings and hybrid weights were chosen on validation data only. Training and the live service share the same code in [`forecaster.py`](ml/ml_service/forecaster.py).

| Folder | Contents |
|---|---|
| `frontend/` | React and Vite app |
| `backend/` | Express API and MongoDB import scripts |
| `ml/ml_service/` | FastAPI service, features and models |
| `ml/forecasting/` | Training, tuning, final test and plots |
| `ml/preprocessing/` | Data cleaning and features |
| `ml/models/` | Version 1 scripts, kept for reference |

## Run it locally

You need Node.js, Python and MongoDB. The project was built with Node 24 and Python 3.13. Commands are for Windows PowerShell, from the project folder.

**1. Install**

```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install -r ml/ml_service/requirements.txt
npm --prefix backend install
npm --prefix frontend install
Copy-Item backend/.env.example backend/.env
```

**2. Add data**

Download the [Time Series Air Quality Data of India (2010-2023)](https://www.kaggle.com/datasets/abhisheksjha/time-series-air-quality-data-of-india-2010-2023) dataset from Kaggle: one CSV of hourly readings per station, plus `stations_info.csv`. The raw and processed files take about 10 GB, so they are not in this repository. Unzip the CSV files into `dataset/raw/`, then prepare them:

```powershell
venv\Scripts\python.exe -m pip install -r ml/requirements.txt
venv\Scripts\python.exe ml/preprocessing/clean_all_stations.py
venv\Scripts\python.exe ml/preprocessing/combine_stations.py
venv\Scripts\python.exe ml/preprocessing/prepare_model_data.py
venv\Scripts\python.exe ml/preprocessing/feature_engineering.py
```

> [!TIP]
> To try the app quickly, put only a few station files in `dataset/raw/`. The trained models are included, so no training is needed.

With MongoDB running, import the readings:

```powershell
node backend/scripts/importAllIndia.js
```

This adds the newest 2,000 readings of each station and takes about 5 minutes. It never changes or deletes existing records.

**3. Start** each service in its own terminal

```powershell
venv\Scripts\python.exe -m uvicorn main:app --app-dir ml/ml_service --port 8000
npm --prefix backend run dev
npm --prefix frontend run dev
```

Open http://localhost:5173.

If the API runs somewhere else, copy `frontend/.env.example` to `frontend/.env` and set `VITE_API_URL`.

## Tests

```powershell
npm --prefix backend test
venv\Scripts\python.exe -m pytest ml/tests
npm --prefix frontend run lint
```

The backend tests need no database or ML service. The ML tests need `ml/requirements.txt`.

## Deploy

[`render.yaml`](render.yaml) describes the three services for [Render](https://render.com)'s free plan. The database can be a free MongoDB Atlas cluster: load it by running `importAllIndia.js` with `MONGODB_URI` set to its address, and use 1,000 readings per station to stay under its 0.5 GB limit. The live service runs the BI-LSTM with NumPy instead of PyTorch, which cuts its memory from about 270 MB to 65 MB.

## Retrain the models

Run these in order after preprocessing. BI-LSTM training takes about 20 minutes on a laptop CPU.

```powershell
venv\Scripts\python.exe ml/forecasting/data.py
venv\Scripts\python.exe ml/forecasting/train_ga_kelm.py
venv\Scripts\python.exe ml/forecasting/train_bilstm.py
venv\Scripts\python.exe ml/forecasting/train_boosting.py
venv\Scripts\python.exe ml/forecasting/tune_hybrid.py
venv\Scripts\python.exe ml/forecasting/evaluate.py
venv\Scripts\python.exe ml/forecasting/plots.py
```

## Limitations

- Forecasts cover the next hour only.
- Sudden pollution spikes are still hard to predict.
- 6 of the 447 stations are in small places with no reliable coordinates, so they are missing from the map. Some stations stopped reporting before March 2023; the map marks their readings as old.
- Map locations are city-level, not exact station positions.

## Data source and credit

- **Dataset:** [Time Series Air Quality Data of India (2010-2023)](https://www.kaggle.com/datasets/abhisheksjha/time-series-air-quality-data-of-india-2010-2023) by Abhishek S Jha on Kaggle, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). It was compiled from the website of the Central Pollution Control Board (CPCB), Government of India.
- **Changes made:** cleaned, combined into one table, given time features and city coordinates, and used to train the models.
- **License terms:** the data, and data made from it such as `stations_coordinates.csv`, can only be used non-commercially, with credit and under the same license.
- **Maps and places:** © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors. Place search by [Photon](https://photon.komoot.io), routes by [OSRM](https://project-osrm.org).
