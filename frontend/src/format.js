// Readings are from Indian stations, so times are always shown in Indian time
const timeZone = 'Asia/Kolkata'

export const formatNumber = value =>
  value != null && Number.isFinite(Number(value)) ? Number(value).toFixed(2) : '—'

export const formatDate = value =>
  value ? new Date(value).toLocaleDateString('en-IN', { timeZone }) : '—'

export const formatHour = value =>
  value
    ? new Date(value).toLocaleString('en-IN', {
      timeZone, day: 'numeric', month: 'short', year: 'numeric', hour: 'numeric'
    })
    : '—'

export const formatDateTime = value =>
  value ? new Date(value).toLocaleString('en-IN', { timeZone }) : '—'
