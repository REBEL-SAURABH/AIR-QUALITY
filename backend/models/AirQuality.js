
const mongoose = require("mongoose");

const airQualitySchema = new mongoose.Schema({
  stationId: {
    type: String,
    required: true,
    index: true
  },
  city: String,
  state: String,
  timestamp: {
    type: Date,
    required: true
  },
  pm25: Number,
  pm10: Number,
  no2: Number,
  so2: Number,
  co: Number,
  ozone: Number,
  temperature: Number,
  humidity: Number
}, { timestamps: true });

module.exports = mongoose.model("AirQuality", airQualitySchema);
