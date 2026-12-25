// Adds the newest readings of every station to MongoDB.
// Existing records are never changed or deleted, so it is safe to run again.
//
//   node backend/scripts/importAllIndia.js [readings per station, default 2000]

const fs = require("fs");
const path = require("path");
const readline = require("readline");
const mongoose = require("mongoose");
require("dotenv").config({ path: path.join(__dirname, "../.env") });

const CSV_PATH = path.join(__dirname, "../../dataset/processed/india_features.csv");
const PER_STATION = Number(process.argv[2] || 2000);

const PM25 = "PM2.5 (ug/m3)";
// The ML service only needs PM2.5 and the sensors; it works the rest out itself
const NOT_SENSORS = /^(From Date|Station|Hour|Day|Month|DayOfWeek|Year|PM2\.5.*)$/;

const toNumber = (text) =>
  text === "" || !Number.isFinite(Number(text)) ? null : Number(text);

function toRecord(line, columns) {
  const values = line.split(",");
  if (values.length !== columns.length) throw new Error(`Unexpected row: ${line}`);

  const row = Object.fromEntries(columns.map((name, i) => [name, values[i]]));
  // CSV times are Indian time
  const timestamp = new Date(`${row["From Date"].replace(" ", "T")}+05:30`);
  const pm25 = toNumber(row[PM25]);
  if (Number.isNaN(timestamp.getTime()) || pm25 === null) return null;

  const features = {};
  for (const name of columns) {
    if (!NOT_SENSORS.test(name)) features[name] = toNumber(row[name]);
  }
  return { stationId: row.Station, timestamp, pm25, features };
}

async function main() {
  if (!Number.isInteger(PER_STATION) || PER_STATION < 24) {
    throw new Error("Readings per station must be a whole number of at least 24");
  }

  await mongoose.connect(process.env.MONGODB_URI);
  const collection = mongoose.connection.collection("historical_air_quality");
  await collection.createIndex({ stationId: 1, timestamp: 1 });

  let columns, stationColumn, station;
  let lines = [];
  let stations = 0, added = 0, alreadyThere = 0;

  const save = async () => {
    const records = lines.slice(-PER_STATION)
      .map((line) => toRecord(line, columns))
      .filter(Boolean);
    lines = [];
    if (!records.length) return;

    const result = await collection.bulkWrite(records.map((record) => ({
      updateOne: {
        filter: { stationId: record.stationId, timestamp: record.timestamp },
        update: { $setOnInsert: record },
        upsert: true
      }
    })), { ordered: false });

    stations++;
    added += result.upsertedCount;
    alreadyThere += result.matchedCount;
    if (stations % 50 === 0) console.log(`${stations} stations done, ${added} readings added`);
  };

  // The CSV is sorted by station and time, so each station's newest rows come last
  const reader = readline.createInterface({ input: fs.createReadStream(CSV_PATH) });
  for await (const line of reader) {
    if (!columns) {
      columns = line.replace(/^\uFEFF/, "").split(",");
      stationColumn = columns.indexOf("Station");
      continue;
    }
    if (!line) continue;

    const id = line.split(",", stationColumn + 1)[stationColumn];
    if (id !== station) {
      await save();
      station = id;
    }
    lines.push(line);
    if (lines.length > PER_STATION * 2) lines = lines.slice(-PER_STATION);
  }
  await save();

  console.log(`Finished: ${stations} stations, ${added} readings added, ${alreadyThere} already there`);
}

main()
  .catch((error) => {
    console.error("Import failed:", error.message);
    process.exitCode = 1;
  })
  .finally(() => mongoose.disconnect());
