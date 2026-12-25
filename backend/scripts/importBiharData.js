
const mongoose = require('mongoose')
const fs = require('fs')
const path = require('path')
const csv = require('csv-parser')
require('dotenv').config({ path: path.join(__dirname, '../.env') })

const BATCH_SIZE = 1000
const CSV_PATH = path.join(
  __dirname,
  '../../dataset/processed/india_features.csv'
)

const COLLECTION = 'historical_air_quality'

async function importBiharData() {
  try {
    await mongoose.connect(process.env.MONGODB_URI)
    console.log('MongoDB connected')

    const collection = mongoose.connection.collection(COLLECTION)

    let batch = []
    let totalProcessed = 0
    let totalBatches = 0

    const flushBatch = async () => {
      if (!batch.length) return

      const operations = batch.map(record => ({
        updateOne: {
          filter: {
            stationId: record.stationId,
            timestamp: record.timestamp
          },
          update: { $set: record },
          upsert: true
        }
      }))

      await collection.bulkWrite(operations, { ordered: false })

      totalProcessed += batch.length
      totalBatches++
      console.log(`Processed: ${totalProcessed} Bihar records`)

      batch = []
    }

    const stream = fs.createReadStream(CSV_PATH)
      .pipe(csv())

    for await (const row of stream) {
      const stationId = String(row.Station || '').trim()

      if (!stationId.startsWith('BR')) continue

      const timestamp = new Date(row['From Date'])
      const pm25 = Number(row['PM2.5 (ug/m3)'])

      if (
        Number.isNaN(timestamp.getTime()) ||
        !Number.isFinite(pm25)
      ) {
        continue
      }

      const features = {}

      for (const [key, value] of Object.entries(row)) {
        if (
          key === 'From Date' ||
          key === 'Station' ||
          key === 'PM2.5 (ug/m3)'
        ) continue

        const number = Number(value)
        features[key] = value === '' || !Number.isFinite(number)
          ? null
          : number
      }

      batch.push({
        stationId,
        timestamp,
        pm25,
        features
      })

      if (batch.length >= BATCH_SIZE) {
        await flushBatch()
      }
    }

    await flushBatch()

    console.log('\nBihar import completed!')
    console.log('Total processed:', totalProcessed)
    console.log('Total batches:', totalBatches)

  } catch (error) {
    console.error('Import failed:', error)
  } finally {
    await mongoose.disconnect()
  }
}

importBiharData()
