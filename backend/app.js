const express = require("express");
const axios = require("axios");
const cors = require("cors");
const fs = require('fs');
const path = require('path');
const csv = require('csv-parser');
const mongoose = require("mongoose");

const AirQuality = require("./models/AirQuality");
const Prediction = require("./models/Prediction");

const app = express();

app.use(cors());
app.use(express.json());

const ML_URL = process.env.ML_SERVICE_URL;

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

// Name and position of every station, from the station list CSV
const readStationInfo = () => new Promise((resolve, reject) => {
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
});

// GET station locations with latest historical PM2.5 readings
app.get('/api/station-locations', async (req, res) => {
  try {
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
      predictedPM25: response.data.prediction.hybrid_prediction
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
    res.status(500).json({ error: error.message });
  }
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

    // The list still works without names if the CSV cannot be read
    const info = await readStationInfo().catch((error) => {
      console.error("Station names unavailable:", error.message);
      return [];
    });
    const names = new Map(info.map((item) => [item.stationId, item]));

    res.json({
      totalStations: stations.length,
      stations: stations.map((station) => {
        const { city, state, location } = names.get(station.stationId) || {};
        return { ...station, city, state, location };
      })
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

    // The ML service picks the inputs it needs by name
    const mlResponse = await axios.post(`${ML_URL}/predict`, {
      records: records.map(({ timestamp, pm25, features }) => ({
        timestamp,
        pm25,
        features
      }))
    });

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

module.exports = app;
