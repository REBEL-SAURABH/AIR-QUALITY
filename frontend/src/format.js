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

// "Delhi, ITO (DL001)", or just the ID when the place is not known
export const stationName = station => {
  const { stationId, city, location } = station
  if (!city) return stationId

  // Locations usually end with the city, which is already shown first
  const suffix = `, ${city}`
  const area = location?.endsWith(suffix)
    ? location.slice(0, -suffix.length)
    : location

  return area && area !== city
    ? `${city}, ${area} (${stationId})`
    : `${city} (${stationId})`
}

// Every typed word must appear somewhere, so "delhi ito" also works
export const matchesSearch = (station, search) => {
  const { stationId, city, state, location } = station
  const text = [stationId, city, state, location].join(' ').toLowerCase()

  return search.toLowerCase().split(/\s+/).every(word => text.includes(word))
}
