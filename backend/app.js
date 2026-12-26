const express = require("express");
const axios = require("axios");
const cors = require("cors");
const fs = require('fs');
const path = require('path');
const csv = require('csv-parser');
const mongoose = require("mongoose");
const { rateLimit } = require("express-rate-limit");

const Prediction = require("./models/Prediction");

const app = express();

// Settings come from environment variables; see .env.example
const {
  // Websites that may call this API, separated by commas
  FRONTEND_URL = "http://localhost:5173",
  // Shared secret, so that only this backend can use the ML service
  ML_API_KEY,
  // Proxies in front of the server; needed to see each visitor's own address
  TRUST_PROXY = 0,
  // Generous, because a free ML server can take a minute to wake up
  ML_TIMEOUT_MS = 100000,
  // The data is historical, so lists can be reused for a while
  CACHE_MS = 10 * 60 * 1000
} = process.env;

app.disable("x-powered-by");
app.set("trust proxy", Number(TRUST_PROXY));
app.use(cors({ origin: FRONTEND_URL.split(",").map((url) => url.trim()) }));

const limitTo = (limit) => rateLimit({
  windowMs: 60 * 1000,
  limit,
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: "Too many requests. Please wait a minute and try again." }
});
app.use("/api", limitTo(120));

// A host name without http:// is accepted too, as some hosting services give only that
const mlAddress = process.env.ML_SERVICE_URL || "";
const ml = axios.create({
  baseURL: mlAddress.includes("://") ? mlAddress : `https://${mlAddress}`,
  headers: ML_API_KEY ? { "X-API-Key": ML_API_KEY } : {}
});

// Visitors get a short message; the details stay in the server log
const serverError = (res, message, error) => {
  console.error(`${message}:`, error.message);
  res.status(500).json({ error: message });
};

// Remembers a result for CACHE_MS. Errors are not remembered.
const cached = (load) => {
  let result, expires = 0;
  return () => {
    if (!result || Date.now() >= expires) {
      expires = Date.now() + Number(CACHE_MS);
      const current = result = load();
      current.catch(() => {
        if (result === current) result = undefined;
      });
    }
    return result;
  };
};

app.param("stationId", (req, res, next, id) => {
  if (/^[A-Z]{2}\d{3}$/.test(id)) return next();
  res.status(400).json({ error: "Unknown station ID" });
});

// Backend health
app.get("/", (req, res) => {
  res.json({ message: "AirGuard Backend is running" });
});

// Complete health check
app.get("/api/health", async (req, res) => {
  const isConnected = mongoose.connection.readyState === 1;
  const mlHealth = await ml.get("/health", { timeout: 10000 })
    .then((response) => response.data)
    .catch(() => null);

  res.status(isConnected && mlHealth ? 200 : 503).json({
    backend: "healthy",
    database: isConnected ? "connected" : "disconnected",
    ml_service: mlHealth || "unavailable"
  });
});

// Readings this much older than the newest one are not comparable with it
const OUTDATED_AFTER_MS = 30 * 24 * 60 * 60 * 1000;

// Name and position of every station, from the station list CSV
const readStationInfo = cached(() => new Promise((resolve, reject) => {
  const filePath = path.join(
    __dirname,
    '../dataset/processed/stations_coordinates.csv'
  );
  const results = [];

  fs.createReadStream(filePath)
    .on('error', reject)
    .pipe(csv())
    .on('data', (row) => {
      results.push({
        stationId: row.file_name,
        state: row.state.trim(),
        city: row.city.trim(),
        location: row.station_location.trim(),
        // Blank coordinates become NaN, not 0
        latitude: parseFloat(row.latitude),
        longitude: parseFloat(row.longitude)
      });
    })
    .on('end', () => resolve(results))
    .on('error', reject);
}));

// GET station locations with latest historical PM2.5 readings
const loadStationLocations = cached(async () => {
  // Stations without coordinates cannot be placed on the map
  const stations = (await readStationInfo())
    .filter(({ latitude, longitude }) =>
      Number.isFinite(latitude) && Number.isFinite(longitude)
    )
    .map(station => ({ ...station, pm25: null, readingTime: null }));

  // Get latest PM2.5 reading for each station
  const collection = mongoose.connection.collection(
    'historical_air_quality'
  );

  const latestReadings = await collection.aggregate([
    // This order matches the index, so only one record per station is read
    { $sort: { stationId: -1, timestamp: -1 } },
    {
      $group: {
        _id: '$stationId',
        pm25: { $first: '$pm25' },
        readingTime: { $first: '$timestamp' }
      }
    }
  ]).toArray();

  const readingMap = new Map(
    latestReadings.map(item => [
      item._id,
      {
        pm25: item.pm25,
        readingTime: item.readingTime
      }
    ])
  );

  const newestTime = latestReadings.reduce(
    (newest, item) => Math.max(newest, item.readingTime.getTime()),
    0
  );

  // Merge coordinates and readings
  const updatedStations = stations.map(station => {
    const reading = readingMap.get(station.stationId);

    return {
      ...station,
      ...reading,
      isOutdated: reading
        ? newestTime - reading.readingTime.getTime() > OUTDATED_AFTER_MS
        : false
    };
  });

  return {
    success: true,
    total: updatedStations.length,
    stationsWithReadings: updatedStations.filter(
      station => station.pm25 != null
    ).length,
    latestReadingTime: newestTime ? new Date(newestTime) : null,
    stations: updatedStations
  };
});

app.get('/api/station-locations', async (req, res) => {
  try {
    res.json(await loadStationLocations());
  } catch (error) {
    serverError(res, "Could not load the station map", error);
  }
});

// Test results of the current models, written by ml/forecasting/evaluate.py
app.get("/api/model-metrics", (req, res) => {
  res.sendFile(
    path.join(__dirname, "../ml/evaluation/forecast_metrics.json"),
    (error) => {
      if (error && !res.headersSent) {
        res.status(500).json({ error: "Model metrics are not available" });
      }
    }
  );
});

// Prediction history
app.get("/api/predictions", async (req, res) => {
  try {
    const history = await Prediction.find()
      .sort({ predictionTime: -1 })
      .limit(100);

    res.json(history);
  } catch (error) {
    serverError(res, "Could not load past predictions", error);
  }
});

// Get all available stations
const loadStations = cached(async () => {
  const stations = await mongoose.connection
    .collection("historical_air_quality")
    .aggregate([
      {
        $group: {
          _id: "$stationId",
          totalRecords: { $sum: 1 },
          latestDate: { $max: "$timestamp" }
        }
      },
      {
        $project: {
          _id: 0,
          stationId: "$_id",
          totalRecords: 1,
          latestDate: 1
        }
      },
      { $sort: { stationId: 1 } }
    ])
    .toArray();

  // The list still works without names if the CSV cannot be read
  const info = await readStationInfo().catch((error) => {
    console.error("Station names unavailable:", error.message);
    return [];
  });
  const names = new Map(info.map((item) => [item.stationId, item]));

  return {
    totalStations: stations.length,
    stations: stations.map((station) => {
      const { city, state, location } = names.get(station.stationId) || {};
      return { ...station, city, state, location };
    })
  };
});

app.get("/api/stations", async (req, res) => {
  try {
    res.json(await loadStations());
  } catch (error) {
    serverError(res, "Could not load the stations", error);
  }
});

// Get historical records of a station
app.get("/api/stations/:stationId/history", async (req, res) => {
  try {
    const records = await mongoose.connection
      .collection("historical_air_quality")
      // The page only plots PM2.5, so the sensor values are not sent
      .find(
        { stationId: req.params.stationId },
        { projection: { _id: 0, timestamp: 1, pm25: 1 } }
      )
      .sort({ timestamp: -1 })
      .limit(100)
      .toArray();

    // Newest 100 records, returned oldest to newest for charts
    records.reverse();

    res.json({
      stationId: req.params.stationId,
      totalRecords: records.length,
      records
    });
  } catch (error) {
    serverError(res, "Could not load the readings", error);
  }
});

// Predict using latest 24 station records. POST, because it saves the forecast
app.post("/api/predict/station/:stationId", limitTo(20), async (req, res) => {
  try {
    const stationId = req.params.stationId;

    const records = await mongoose.connection
      .collection("historical_air_quality")
      .find({ stationId })
      .sort({ timestamp: -1 })
      .limit(24)
      .toArray();

    if (records.length < 24) {
      return res.status(400).json({
        error: "Not enough historical records",
        availableRecords: records.length,
        requiredRecords: 24
      });
    }

    // Convert to chronological order
    records.reverse();

    // The ML service picks the inputs it needs by name
    const mlResponse = await ml.post("/predict", {
      records: records.map(({ timestamp, pm25, features }) => ({
        timestamp,
        pm25,
        features
      }))
    }, { timeout: Number(ML_TIMEOUT_MS) });

    const predictionData = mlResponse.data;

    const savedPrediction = await Prediction.create({
      stationId,
      predictedPM25: predictionData.prediction.hybrid_prediction,
      forecastFor: predictionData.prediction.forecast_for
    });

    res.json({
      stationId,
      inputRecords: 24,
      lastObservation: records[23].timestamp,
      prediction: predictionData,
      saved: true,
      predictionId: savedPrediction._id
    });

  } catch (error) {
    // No response, or a gateway error, means the ML service cannot be reached
    if (axios.isAxiosError(error) && !(error.response?.status < 502)) {
      console.error("ML service unreachable:", error.message);
      return res.status(503).json({
        error: "The ML prediction service is not available. Try again in a minute."
      });
    }

    serverError(res, "Station prediction failed", error);
  }
});

app.use((req, res) => {
  res.status(404).json({ error: "Not found" });
});

module.exports = app;
