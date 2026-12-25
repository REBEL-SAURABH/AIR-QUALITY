
const mongoose = require("mongoose");
const csv = require("csv-parser");
const fs = require("fs");
const path = require("path");
require("dotenv").config({ path: path.join(__dirname, "../.env") });

const CSV_PATH = path.resolve(
  __dirname,
  "../../dataset/processed/india_features.csv"
);

const MAX_STATIONS = 20;
const MAX_RECORDS_PER_STATION = 5000;
const BATCH_SIZE = 1000;

async function importData() {
  try {
    await mongoose.connect(process.env.MONGODB_URI);
    console.log("MongoDB connected");

    const collection = mongoose.connection.collection("historical_air_quality");

    // First pass: identify first 20 stations
    const stations = new Set();

    await new Promise((resolve, reject) => {
      fs.createReadStream(CSV_PATH)
        .pipe(csv())
        .on("data", (row) => {
          if (stations.size < MAX_STATIONS && row.Station) {
            stations.add(row.Station);
          }
        })
        .on("end", resolve)
        .on("error", reject);
    });

    const selectedStations = [...stations];

    console.log("Selected stations:", selectedStations);

    // Clear previous imported data
    await collection.deleteMany({
      stationId: { $in: selectedStations }
    });

    const counts = {};
    selectedStations.forEach(id => counts[id] = 0);

    let batch = [];
    let total = 0;

    const flushBatch = async () => {
      if (!batch.length) return;

      await collection.insertMany(batch, { ordered: false });
      console.log("Imported records:", total);
      batch = [];
    };

    // for await reads the next row only after the current one is handled,
    // so rows do not pile up in memory while a batch is being saved
    for await (const row of fs.createReadStream(CSV_PATH).pipe(csv())) {
      const stationId = row.Station;

      if (
        !selectedStations.includes(stationId) ||
        counts[stationId] >= MAX_RECORDS_PER_STATION
      ) {
        continue;
      }

      const timestamp = new Date(row["From Date"]);
      if (Number.isNaN(timestamp.getTime())) continue;

      const features = {};

      for (const [key, value] of Object.entries(row)) {
        if (key !== "Station" && key !== "From Date") {
          const number = Number(value);
          features[key] =
            value === "" || !Number.isFinite(number) ? null : number;
        }
      }

      batch.push({
        stationId,
        timestamp,
        pm25: features["PM2.5 (ug/m3)"],
        features
      });

      counts[stationId]++;
      total++;

      if (batch.length >= BATCH_SIZE) await flushBatch();
    }

    await flushBatch();

    await collection.createIndex({ stationId: 1, timestamp: 1 });

    console.log("\nImport completed!");
    console.log("Total records:", total);
    console.log("Station counts:", counts);

  } catch (error) {
    console.error("Import failed:", error);
  } finally {
    await mongoose.disconnect();
  }
}

importData();
