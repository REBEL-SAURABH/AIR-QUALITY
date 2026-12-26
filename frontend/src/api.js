import axios from 'axios'

export const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:5000/api'

const api = axios.create({ baseURL: API_URL })

// A free server sleeps when unused; this wakes the ML service before it is needed
export const wakeServer = () => api.get('/health').catch(() => {})

export const fetchPredictions = async () => (await api.get('/predictions')).data

export const fetchStations = async () => (await api.get('/stations')).data.stations

export const fetchHistory = async station => {
  const { data } = await api.get(
    `/stations/${encodeURIComponent(station)}/history`
  )

  return data.records
    .map(item => ({ time: item.timestamp, pm: Number(item.pm25) }))
    .filter(item => Number.isFinite(item.pm))
}

export const fetchPrediction = async station => {
  const { data } = await api.post(
    `/predict/station/${encodeURIComponent(station)}`
  )

  return data.prediction.prediction
}

export const predictionErrorMessage = error => {
  const body = error.response?.data

  if (!body?.error) return 'Prediction failed. Check that the backend is running.'

  if (body.requiredRecords) {
    return `${body.error}: ${body.availableRecords} available, ${body.requiredRecords} needed.`
  }

  return body.error
}
