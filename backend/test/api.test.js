// API tests. MongoDB and the ML service are replaced with small fakes,
// so these run anywhere: npm --prefix backend test
const { test, before, after, beforeEach } = require("node:test");
const assert = require("node:assert/strict");
const http = require("node:http");
const mongoose = require("mongoose");

const Prediction = require("../models/Prediction");

const HOUR = 60 * 60 * 1000;
const NEWEST = Date.UTC(2023, 2, 31, 17, 30);

let records, latest, mlReply, mlRequest, saved;
let api, ml, base;

const listen = (server) =>
  new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server.address().port)));

const get = async (path) => {
  const response = await fetch(base + path);
  return { status: response.status, body: await response.json() };
};

const makeRecords = (count) =>
  Array.from({ length: count }, (_, i) => ({
    stationId: "BR001",
    timestamp: new Date(NEWEST - i * HOUR),
    pm25: 100 + i,
    features: { "RH (%)": 50 }
  })).reverse();

// Supports the find().sort().limit() and aggregate() calls the API makes
const fakeCollection = {
  find: ({ stationId }) => {
    let rows = records.filter((r) => r.stationId === stationId);
    const cursor = {
      sort: ({ timestamp }) => {
        rows = [...rows].sort((a, b) => timestamp * (a.timestamp - b.timestamp));
        return cursor;
      },
      limit: (n) => {
        rows = rows.slice(0, n);
        return cursor;
      },
      toArray: async () => rows
    };
    return cursor;
  },
  aggregate: () => ({ toArray: async () => latest })
};

before(async () => {
  ml = http.createServer((req, res) => {
    let text = "";
    req.on("data", (part) => (text += part));
    req.on("end", () => {
      mlRequest = JSON.parse(text);
      res.writeHead(mlReply.status, { "content-type": "application/json" });
      res.end(JSON.stringify(mlReply.body));
    });
  });
  process.env.ML_SERVICE_URL = `http://127.0.0.1:${await listen(ml)}`;

  mongoose.connection.collection = () => fakeCollection;
  Prediction.create = async (data) => {
    saved.push(data);
    return { _id: "test-id", ...data };
  };

  // Loaded after ML_SERVICE_URL is set
  api = http.createServer(require("../app"));
  base = `http://127.0.0.1:${await listen(api)}`;
});

after(() => {
  api.close();
  ml.close();
});

beforeEach(() => {
  records = makeRecords(150);
  latest = [];
  saved = [];
  mlRequest = null;
  mlReply = {
    status: 200,
    body: { success: true, prediction: { hybrid_prediction: 62.99, forecast_for: "2023-03-31T18:30:00Z" } }
  };
});

test("history returns the newest 100 records, oldest first", async () => {
  const { body } = await get("/api/stations/BR001/history");
  const times = body.records.map((r) => Date.parse(r.timestamp));

  assert.equal(times.length, 100);
  assert.equal(times.at(-1), NEWEST);
  assert.deepEqual(times, [...times].sort((a, b) => a - b));
});

test("stations without coordinates are left out", async () => {
  const { body } = await get("/api/station-locations");
  const ids = body.stations.map((s) => s.stationId);

  assert.ok(ids.includes("BR001"));
  assert.ok(!ids.includes("CG011"));
  assert.ok(body.stations.every((s) => s.latitude && s.longitude));
});

test("the station list includes city and state, also without coordinates", async () => {
  latest = [
    { stationId: "DL001", totalRecords: 2000 },
    { stationId: "CG011", totalRecords: 300 },
    { stationId: "XX999", totalRecords: 1 }
  ];
  const { body } = await get("/api/stations");
  const [delhi, tumidih, unknown] = body.stations;

  assert.equal(delhi.city, "Delhi");
  assert.equal(delhi.state, "Delhi");
  assert.equal(tumidih.state, "Chhattisgarh");
  assert.deepEqual(unknown, { stationId: "XX999", totalRecords: 1 });
});

test("readings over 30 days older than the newest are marked outdated", async () => {
  latest = [
    { _id: "BR001", pm25: 63, readingTime: new Date(NEWEST) },
    { _id: "BR002", pm25: 40, readingTime: new Date(NEWEST - 29 * 24 * HOUR) },
    { _id: "AP001", pm25: 27, readingTime: new Date(NEWEST - 31 * 24 * HOUR) }
  ];
  const { body } = await get("/api/station-locations");
  const outdated = body.stations.filter((s) => s.isOutdated).map((s) => s.stationId);

  assert.deepEqual(outdated, ["AP001"]);
  assert.equal(body.stationsWithReadings, 3);
});

test("a prediction sends the last 24 records in order and saves the result", async () => {
  const { status, body } = await get("/api/predict/station/BR001");

  assert.equal(status, 200);
  assert.equal(body.prediction.prediction.hybrid_prediction, 62.99);
  assert.equal(mlRequest.records.length, 24);
  assert.equal(Date.parse(mlRequest.records.at(-1).timestamp), NEWEST);
  assert.equal(mlRequest.records.at(-1).pm25, 100);
  assert.deepEqual(saved, [{
    stationId: "BR001", predictedPM25: 62.99, forecastFor: "2023-03-31T18:30:00Z"
  }]);
});

test("too few records gives a clear error", async () => {
  records = makeRecords(5);
  const { status, body } = await get("/api/predict/station/BR001");

  assert.equal(status, 400);
  assert.equal(body.availableRecords, 5);
  assert.equal(saved.length, 0);
});

test("an ML service error is passed on with its reason", async () => {
  mlReply = { status: 400, body: { detail: "Records must be in time order" } };
  const { status, body } = await get("/api/predict/station/BR001");

  assert.equal(status, 500);
  assert.equal(body.details, "Records must be in time order");
});

test("model metrics include the baseline and the hybrid", async () => {
  const { status, body } = await get("/api/model-metrics");

  assert.equal(status, 200);
  assert.ok(body.all_india.models.Hybrid.RMSE < body.all_india.models["Last reading"].RMSE);
});
