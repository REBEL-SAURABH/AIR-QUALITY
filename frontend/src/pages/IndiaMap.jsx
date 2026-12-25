import { useEffect, useState } from 'react'
import { MapContainer, TileLayer, CircleMarker, Popup } from 'react-leaflet'
import 'leaflet/dist/leaflet.css'
import { API_URL } from '../api'
import { formatDate, formatNumber, matchesSearch, stationName } from '../format'

const INDIA_BOUNDS = [[6.5, 68], [36, 97.5]]
const NO_DATA_COLOR = '#94a3b8'

const LEVELS = [
  { name: 'Good (0–30)', max: 30, color: '#22c55e' },
  { name: 'Satisfactory (31–60)', max: 60, color: '#a3e635' },
  { name: 'Moderate (61–90)', max: 90, color: '#facc15' },
  { name: 'Poor (91–120)', max: 120, color: '#f97316' },
  { name: 'Very Poor (121–250)', max: 250, color: '#ef4444' },
  { name: 'Severe (above 250)', max: Infinity, color: '#991b1b' }
]

const getColor = pm25 =>
  pm25 == null ? NO_DATA_COLOR : LEVELS.find(level => pm25 <= level.max).color

const average = stations =>
  stations.length
    ? stations.reduce((sum, { pm25 }) => sum + pm25, 0) / stations.length
    : null

// Positions are city-level, so each city gets one marker for all its stations
const groupByCity = stations => {
  const cities = new Map()
  for (const station of stations) {
    const key = `${station.city}, ${station.state}`
    cities.set(key, [...(cities.get(key) || []), station])
  }

  return [...cities].map(([name, members]) => {
    const withReading = members.filter(({ pm25 }) => pm25 != null)
    const recent = withReading.filter(({ isOutdated }) => !isOutdated)

    return {
      name,
      position: [members[0].latitude, members[0].longitude],
      stations: members,
      recentCount: recent.length,
      // Old readings are only used when the city has nothing newer
      pm25: average(recent.length ? recent : withReading),
      isOutdated: !recent.length && withReading.length > 0
    }
  })
}

function CityPopup({ city }) {
  return (
    <div className="city-popup">
      <strong>{city.name}</strong>
      <p>
        {city.pm25 == null
          ? 'No readings available'
          : city.isOutdated
            ? 'Old readings only: not comparable with other cities'
            : `Average PM2.5: ${formatNumber(city.pm25)} µg/m³ (${city.recentCount} ${
              city.recentCount === 1 ? 'station' : 'stations'})`}
      </p>
      <ul>
        {city.stations.map(station => (
          <li key={station.stationId}>
            {stationName(station)}:{' '}
            {station.pm25 == null
              ? 'no reading'
              : <><b>{formatNumber(station.pm25)}</b> on {formatDate(station.readingTime)}</>}
            {station.isOutdated && ' (old)'}
          </li>
        ))}
      </ul>
    </div>
  )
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
  const matches = stations.filter(station =>
    matchesSearch(station, search) &&
    (selectedState === 'All' || station.state === selectedState)
  )
  const cities = groupByCity(matches)

  return (
    <div>
      <div className="map-summary">
        <h2>India Monitoring Stations</h2>
        <p>Each circle is a city. Click it to see its stations.</p>
      </div>

      <div className="map-controls">
        <input
          type="text"
          placeholder="Search city, state or station ID..."
          value={search}
          onChange={e => setSearch(e.target.value)}
        />

        <select
          aria-label="State"
          value={selectedState}
          onChange={e => setSelectedState(e.target.value)}
        >
          <option value="All">All States</option>
          {states.map(state => (
            <option key={state} value={state}>{state}</option>
          ))}
        </select>

        <p>
          Showing {matches.length} of {stations.length} stations
          in {cities.length} {cities.length === 1 ? 'city' : 'cities'}
        </p>
      </div>

      <MapContainer
        bounds={INDIA_BOUNDS}
        zoomSnap={0.25}
        scrollWheelZoom
        style={{ height: '600px', width: '100%', borderRadius: '12px' }}
      >
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />

        {cities.map(city => (
          <CircleMarker
            key={city.name}
            center={city.position}
            // Slightly larger for cities with many stations
            radius={6 + Math.min(Math.sqrt(city.stations.length - 1) * 1.5, 8)}
            pathOptions={{
              color: city.isOutdated ? getColor(city.pm25) : '#1e293b',
              fillColor: getColor(city.pm25),
              // Hollow circle = readings too old to compare with the others
              fillOpacity: city.isOutdated ? 0.1 : 0.9,
              weight: city.isOutdated ? 2 : 1
            }}
          >
            <Popup maxHeight={260}><CityPopup city={city} /></Popup>
          </CircleMarker>
        ))}
      </MapContainer>

      <div className="map-legend">
        {LEVELS.map(({ name, color }) => (
          <span key={name}><i style={{ background: color }} />{name}</span>
        ))}
        <span><i style={{ background: NO_DATA_COLOR }} />No data</span>
        <span><i className="hollow" />Hollow: old readings only</span>
      </div>

      <p className="map-notice">
        Colours show the average of each city&apos;s latest one-hour readings.
        The colour levels are meant for 24-hour averages, so this is a rough
        guide and not an official AQI. Circles mark the city, not the exact
        station. Readings are historical, not live
        {latestReadingTime && (
          <>; the newest is from {formatDate(latestReadingTime)}</>
        )}
        . Readings more than 30 days older than that are marked as old.
      </p>
    </div>
  )
}
