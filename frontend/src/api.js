import axios from 'axios'

export const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:5000/api'

const api = axios.create({ baseURL: API_URL })

export const fetchPredictions = async () => (await api.get('/predictions')).data

export const fetchDashboard = async () => {
  const [stations, predictions] = await Promise.all([
    api.get('/stations'),
    fetchPredictions().catch(() => [])
  ])

  return { stations: stations.data.stations, predictions }
}

export const fetchHistory = async station => {
  const { data } = await api.get(
    `/stations/${encodeURIComponent(station)}/history`
  )

  return data.records
    .map(item => ({ time: item.timestamp, pm: Number(item.pm25) }))
    .filter(item => Number.isFinite(item.pm))
}

export const fetchPrediction = async station => {
  const { data } = await api.get(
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

  return typeof body.details === 'string'
    ? `${body.error}: ${body.details}`
    : body.error
}
