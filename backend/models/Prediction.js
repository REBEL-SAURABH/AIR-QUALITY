
const mongoose = require("mongoose");

const predictionSchema = new mongoose.Schema({
  stationId: {
    type: String,
    required: true
  },
  predictedPM25: {
    type: Number,
    required: true
  },
  // The hour the forecast is about; missing on predictions saved before this field
  forecastFor: {
    type: Date
  },
  model: {
    type: String,
    default: "GA-KELM + BI-LSTM Hybrid"
  },
  predictionTime: {
    type: Date,
    default: Date.now
  }
}, { timestamps: true });

module.exports = mongoose.model("Prediction", predictionSchema);
