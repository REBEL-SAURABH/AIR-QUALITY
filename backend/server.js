
const express = require("express");
const axios = require("axios");
const cors = require("cors");
const fs = require('fs');
const path = require('path');
const csv = require('csv-parser');
const mongoose = require("mongoose");
require("dotenv").config();

const AirQuality = require("./models/AirQuality");
const Prediction = require("./models/Prediction");

const app = express();

app.use(cors());
app.use(express.json());

const PORT = process.env.PORT || 5000;
const ML_URL = process.env.ML_SERVICE_URL;

// MongoDB connection
mongoose.connect(process.env.MONGODB_URI)
  .then(() => console.log("MongoDB connected successfully"))
  .catch((error) => console.error("MongoDB error:", error.message));

// Backend health
app.get("/", (req, res) => {
  res.json({ message: "AirGuard Backend is running" });
});

// Complete health check
app.get("/api/health", async (req, res) => {
  try {
    const response = await axios.get(`${ML_URL}/health`);

    res.json({
      backend: "healthy",
      database: mongoose.connection.readyState === 1
        ? "connected" : "disconnected",
      ml_service: response.data
    });
  } catch (error) {
    res.status(503).json({
      backend: "healthy",
      database: mongoose.connection.readyState === 1
        ? "connected" : "disconnected",
      ml_service: "unavailable"
    });
  }
});

// Readings this much older than the newest one are not comparable with it
const OUTDATED_AFTER_MS = 30 * 24 * 60 * 60 * 1000;

// GET station locations with latest historical PM2.5 readings
app.get('/api/station-locations', async (req, res) => {
  try {
    const filePath = path.join(
      __dirname,
      '../dataset/processed/stations_coordinates.csv'
    );

    // Read station coordinates
    const stations = await new Promise((resolve, reject) => {
      const results = [];

      fs.createReadStream(filePath)
        .pipe(csv())
        .on('data', (row) => {
          // Number('') is 0, so treat blank coordinates as missing
          const latitude = parseFloat(row.latitude);
          const longitude = parseFloat(row.longitude);

          if (
            Number.isFinite(latitude) &&
            Number.isFinite(longitude)
          ) {
            results.push({
              stationId: row.file_name,
              state: row.state,
              city: row.city,
              location: row.station_location,
              latitude,
              longitude,
              pm25: null,
              readingTime: null
            });
          }
        })
        .on('end', () => resolve(results))
        .on('error', reject);
    });

    // Get latest PM2.5 reading for each station
    const collection = mongoose.connection.collection(
      'historical_air_quality'
    );

    const latestReadings = await collection.aggregate([
      { $sort: { timestamp: -1 } },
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

    res.json({
      success: true,
      total: updatedStations.length,
      stationsWithReadings: updatedStations.filter(
        station => station.pm25 != null
      ).length,
      latestReadingTime: newestTime ? new Date(newestTime) : null,
      stations: updatedStations
    });

  } catch (error) {
    console.error('Station locations error:', error);

    res.status(500).json({
      success: false,
      message: error.message
    });
  }
});

// Save air quality record
app.post("/api/air-quality", async (req, res) => {
  try {
    const record = await AirQuality.create(req.body);
    res.status(201).json({
      message: "Air quality record saved",
      data: record
    });
  } catch (error) {
    res.status(400).json({ error: error.message });
  }
});

// Get station air quality history
app.get("/api/air-quality/:stationId", async (req, res) => {
  try {
    const records = await AirQuality.find({
      stationId: req.params.stationId
    }).sort({ timestamp: -1 }).limit(100);

    res.json(records);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Predict PM2.5 using Python ML service
app.post("/api/predict", async (req, res) => {
  try {
    const response = await axios.post(
      `${ML_URL}/predict`,
      req.body
    );

    const prediction = await Prediction.create({
      stationId: req.body.stationId || "unknown",
      predictedPM25: response.data.prediction
    });

    res.json({
      message: "Prediction successful",
      prediction: response.data,
      savedRecord: prediction
    });
  } catch (error) {
    res.status(500).json({
      error: "Prediction failed",
      details: error.response?.data || error.message
    });
  }
});

// Prediction history
app.get("/api/predictions", async (req, res) => {
  try {
    const history = await Prediction.find()
      .sort({ predictionTime: -1 })
      .limit(100);

    res.json(history);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.listen(PORT, () => {
  console.log(`AirGuard Backend running on port ${PORT}`);
});




// Get all available stations
app.get("/api/stations", async (req, res) => {
  try {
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

    res.json({
      totalStations: stations.length,
      stations
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Get historical records of a station
app.get("/api/stations/:stationId/history", async (req, res) => {
  try {
    const records = await mongoose.connection
      .collection("historical_air_quality")
      .find({ stationId: req.params.stationId })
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
    res.status(500).json({ error: error.message });
  }
});



const FEATURES = [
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
];

// Predict using latest 24 station records
app.get("/api/predict/station/:stationId", async (req, res) => {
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

    const sequence = records.map(record =>
      FEATURES.map(feature => {
        const value = record.features[feature];
        return value === null || value === undefined
          ? null
          : Number(value);
      })
    );

    // Send sequence to Python ML service
    const mlResponse = await axios.post(
      `${ML_URL}/predict`,
      { sequence }
    );

    const predictionData = mlResponse.data;

    const predictedPM25 =
  predictionData.prediction?.hybrid_prediction ??
  predictionData.hybrid_prediction ??
  predictionData.prediction?.predictedPM25 ??
  predictionData.prediction;

    if (predictedPM25 === undefined) {
      return res.status(502).json({
        error: "ML response does not contain a recognized prediction field",
        mlResponse: predictionData
      });
    }

    const savedPrediction = await Prediction.create({
      stationId,
      predictedPM25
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
    // A request error without a response means the ML service is unreachable
    if (axios.isAxiosError(error) && !error.response) {
      return res.status(503).json({
        error: "The ML prediction service is not running"
      });
    }

    res.status(500).json({
      error: "Station prediction failed",
      details: error.response?.data?.detail || error.message
    });
  }
});
