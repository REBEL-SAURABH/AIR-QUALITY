require("dotenv").config({ path: require("path").join(__dirname, ".env") });

const mongoose = require("mongoose");
const app = require("./app");

const PORT = process.env.PORT || 5000;
const RETRY_MS = 5000;

// Keeps trying when MongoDB is down at start; later drops reconnect by themselves
const connect = () =>
  mongoose.connect(process.env.MONGODB_URI, { serverSelectionTimeoutMS: 10000 })
    .then(() => console.log("MongoDB connected successfully"))
    .catch((error) => {
      console.error(`MongoDB error, trying again in ${RETRY_MS / 1000} s:`, error.message);
      setTimeout(connect, RETRY_MS);
    });

connect();

app.listen(PORT, () => {
  console.log(`AirGuard Backend running on port ${PORT}`);
});
