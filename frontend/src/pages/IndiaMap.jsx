import { useEffect, useState } from 'react'
import { MapContainer, TileLayer, CircleMarker, Popup } from 'react-leaflet'
import 'leaflet/dist/leaflet.css'
import { API_URL } from '../api'
import { formatDate, formatDateTime } from '../format'


const getPM25Color = (value) => {
  if (value == null || !Number.isFinite(Number(value))) return '#94a3b8'

  const pm = Number(value)

  if (pm <= 30) return '#22c55e'       // Good
  if (pm <= 60) return '#a3e635'       // Satisfactory
  if (pm <= 90) return '#facc15'       // Moderate
  if (pm <= 120) return '#f97316'      // Poor
  if (pm <= 250) return '#ef4444'      // Very Poor
  return '#991b1b'                     // Severe
}

export default function IndiaMap() {
  const [stations, setStations] = useState([])
  const [latestReadingTime, setLatestReadingTime] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [search, setSearch] = useState('')
const [selectedState, setSelectedState] = useState('All')

  useEffect(() => {
    fetch(`${API_URL}/station-locations`)
      .then(res => {
        if (!res.ok) throw new Error('Failed to load stations')
        return res.json()
      })
      .then(data => {
        setStations(data.stations || [])
        setLatestReadingTime(data.latestReadingTime)
      })
      .catch(err => setError(err.message))
      .finally(() => setLoading(false))
  }, [])

  if (loading) return <p>Loading India station map...</p>
  if (error) return <p>Error: {error}</p>

  const states = [...new Set(stations.map(s => s.state))].sort()

const filteredStations = stations.filter(station => {
  const matchesSearch = [
    station.stationId,
    station.city,
    station.state
  ].some(value =>
    value?.toLowerCase().includes(search.toLowerCase())
  )

  const matchesState =
    selectedState === 'All' || station.state === selectedState

  return matchesSearch && matchesState
})

  return (
    <div>
      <div className="map-summary">
        <h2>India Monitoring Stations</h2>
        <p>{stations.length} station locations available</p>
      </div>

      <div className="map-controls">
  <input
    type="text"
    placeholder="Search city or station ID..."
    value={search}
    onChange={e => setSearch(e.target.value)}
  />

  <select
    value={selectedState}
    onChange={e => setSelectedState(e.target.value)}
  >
    <option value="All">All States</option>
    {states.map(state => (
      <option key={state} value={state}>{state}</option>
    ))}
  </select>

  <p>Showing {filteredStations.length} of {stations.length} locations</p>
</div>

      <MapContainer
        center={[22.5, 82]}
        zoom={4}
        scrollWheelZoom={true}
        style={{ height: '600px', width: '100%', borderRadius: '12px' }}
      >
        <TileLayer
          attribution='&copy; OpenStreetMap contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />

        {filteredStations.map(station => (
          <CircleMarker
  key={station.stationId}
  center={[station.latitude, station.longitude]}
  radius={7}
  pathOptions={{
    color: getPM25Color(station.pm25),
    fillColor: getPM25Color(station.pm25),
    // Hollow circle = reading too old to compare with the others
    fillOpacity: station.isOutdated ? 0.1 : 0.85,
    weight: station.isOutdated ? 2 : 1
  }}
>
  <Popup>
    <strong>{station.stationId}</strong>
    <br />
    {station.city}, {station.state}
    <br />
    PM2.5: {
      station.pm25 != null
        ? `${Number(station.pm25).toFixed(2)} µg/m³`
        : 'Reading unavailable'
    }
    <br />
    Reading date: {
      station.readingTime
        ? formatDateTime(station.readingTime)
        : 'Unavailable'
    }
    {station.isOutdated && (
      <><br /><strong>Old reading: not comparable with newer ones</strong></>
    )}
  </Popup>
</CircleMarker>
        ))}
      </MapContainer>

      <div className="map-legend">
  <span>🟢 Good (0–30)</span>
  <span>🟩 Satisfactory (31–60)</span>
  <span>🟡 Moderate (61–90)</span>
  <span>🟠 Poor (91–120)</span>
  <span>🔴 Very Poor (121–250)</span>
  <span>🟥 Severe (250+)</span>
  <span>⚪ No Data</span>
  <span>⭕ Hollow: old reading</span>
</div>

      <p className="map-notice">
        Note: Locations are approximate city-level coordinates, not exact
        monitoring station positions. Readings are historical, not live
        {latestReadingTime && (
          <>; the newest is from {formatDate(latestReadingTime)}</>
        )}
        . Hollow circles mark readings more than 30 days older than that.
      </p>
    </div>
  )
}
