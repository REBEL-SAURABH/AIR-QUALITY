import { useState } from 'react'
import {
  MapContainer,
  TileLayer,
  Marker,
  Popup,
  Polyline
} from 'react-leaflet'
import L from 'leaflet'
import markerIcon from 'leaflet/dist/images/marker-icon.png'
import markerIcon2x from 'leaflet/dist/images/marker-icon-2x.png'
import markerShadow from 'leaflet/dist/images/marker-shadow.png'
import 'leaflet/dist/leaflet.css'
import { API_URL } from '../api'
import PlaceInput from '../components/PlaceInput'
import { formatDate } from '../format'
import { searchPlaces } from '../places'

// Leaflet cannot find its own pin images in a production build
const pin = L.icon({
  ...L.Icon.Default.prototype.options,
  iconUrl: markerIcon,
  iconRetinaUrl: markerIcon2x,
  shadowUrl: markerShadow
})

function haversine(a, b) {
  const R = 6371
  const rad = value => value * Math.PI / 180

  const dLat = rad(b[0] - a[0])
  const dLng = rad(b[1] - a[1])

  const x =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(rad(a[0])) *
    Math.cos(rad(b[0])) *
    Math.sin(dLng / 2) ** 2

  return 2 * R * Math.asin(Math.sqrt(x))
}

const NEARBY_KM = 5
const EMPTY_PLACE = { label: '', position: null }

function isNearRoute(routeCoordinates, station) {
  const position = [station.latitude, station.longitude]

  // Cheap check first: 0.06 degrees is always more than 5 km within India
  return routeCoordinates.some(point =>
    Math.abs(point[0] - position[0]) < 0.06 &&
    Math.abs(point[1] - position[1]) < 0.06 &&
    haversine(point, position) <= NEARBY_KM
  )
}

function calculateExposure(routeCoordinates, stations) {
  const nearby = stations.filter(station =>
    Number.isFinite(station.pm25) &&
    !station.isOutdated &&
    isNearRoute(routeCoordinates, station)
  )

  if (!nearby.length) {
    return { average: null, count: 0 }
  }

  const average = nearby.reduce(
    (sum, s) => sum + Number(s.pm25), 0
  ) / nearby.length

  return {
    average: Number(average.toFixed(2)),
    count: nearby.length
  }
}

export default function RoutePlanner() {
  const [origin, setOrigin] = useState(EMPTY_PLACE)
  const [destination, setDestination] = useState(EMPTY_PLACE)
  const [loading, setLoading] = useState(false)
  const [route, setRoute] = useState(null)
  const [error, setError] = useState('')
  const [selectedRouteIndex, setSelectedRouteIndex] = useState(null)
  const selectedRoute = route?.routes[selectedRouteIndex] ?? null

  const routeLabel = index => {
    if (route.routes.length === 1) return 'Only route found'
    if (index !== route.recommendedIndex) return 'Alternative route'
    return route.isComparable ? 'Lowest estimated PM2.5' : 'Shortest route'
  }

  // Text typed without choosing a suggestion uses the best match
  const findPosition = async ({ label, position }) => {
    if (position) return position

    const [best] = await searchPlaces(label)
    if (!best) throw new Error(`Location not found: ${label}`)
    return best.position
  }

  const findRoute = async e => {
    e.preventDefault()
    setLoading(true)
    setError('')
    setRoute(null)

    try {
      const [start, end, stationResponse] = await Promise.all([
        findPosition(origin),
        findPosition(destination),
        fetch(`${API_URL}/station-locations`)
      ])

      if (!stationResponse.ok) {
        throw new Error('Could not load station readings')
      }

      const stationData = await stationResponse.json()

      const response = await fetch(
        `https://router.project-osrm.org/route/v1/driving/${start[1]},${start[0]};${end[1]},${end[0]}?overview=full&geometries=geojson&alternatives=true`
      )

      if (!response.ok) throw new Error('Route service unavailable')

      const data = await response.json()

      if (data.code !== 'Ok' || !data.routes?.length) {
        throw new Error('Route not found')
      }

      const candidates = data.routes.map(candidate => {
        const coordinates = candidate.geometry.coordinates.map(
          ([lng, lat]) => [lat, lng]
        )

        const exposure = calculateExposure(
          coordinates,
          stationData.stations || []
        )

        return {
          coordinates,
          distance: candidate.distance / 1000,
          duration: Math.round(candidate.duration / 60),
          ...exposure
        }
      })

      const indexOfLowest = (list, key) =>
        candidates.indexOf(
          list.reduce((best, item) => (item[key] < best[key] ? item : best))
        )

      // Routes can only be ranked by pollution if their estimates differ.
      const withData = candidates.filter(r => r.average != null)
      const isComparable = new Set(withData.map(r => r.average)).size > 1

      const recommendedIndex = isComparable
        ? indexOfLowest(withData, 'average')
        : indexOfLowest(candidates, 'distance')

      setRoute({
        start,
        end,
        routes: candidates,
        isComparable,
        recommendedIndex,
        latestReadingTime: stationData.latestReadingTime
      })
      setSelectedRouteIndex(recommendedIndex)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="route-planner">
      <h2>Low-Pollution Route Planner</h2>
      <p>Route selection based on available historical monitoring data.</p>

      <form onSubmit={findRoute} className="route-form">
        <PlaceInput
          place={origin}
          onChange={setOrigin}
          placeholder="Starting location"
        />
        <PlaceInput
          place={destination}
          onChange={setDestination}
          placeholder="Destination"
        />

        <button type="submit" disabled={loading}>
          {loading ? 'Analyzing routes...' : 'Find Cleaner Route'}
        </button>
      </form>

      {error && <p className="route-error">{error}</p>}

      {route && (
        <>
          <div className="route-summary">
  {selectedRoute && (
    <>
      <h3>{routeLabel(selectedRouteIndex)}</h3>

      {route.routes.length > 1 && !route.isComparable && (
        <p>
          The available data cannot tell these routes apart on pollution,
          so the shortest one is suggested.
        </p>
      )}

      <p>Distance: {selectedRoute.distance.toFixed(2)} km</p>

      <p>
        Estimated driving time: {selectedRoute.duration} minutes
      </p>

      <p>Routes checked: {route.routes.length}</p>

      {selectedRoute.average != null ? (
        <>
          <h3>
            Estimated nearby PM2.5: {selectedRoute.average} µg/m³
          </h3>
          <p>
            Based on {selectedRoute.count} monitoring
            {selectedRoute.count === 1 ? ' station' : ' stations'} in places
            within about 5 km of the route. Readings are historical, up to{' '}
            {formatDate(route.latestReadingTime)}.
          </p>
        </>
      ) : (
        <p>No nearby historical monitoring readings available for this route.</p>
      )}
    </>
  )}
</div>

          <MapContainer
            bounds={route.routes.flatMap(item => item.coordinates)}
            scrollWheelZoom
            style={{ height: '500px', width: '100%', borderRadius: '12px' }}
          >
            <TileLayer
              attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors, routes by <a href="https://project-osrm.org">OSRM</a>'
              url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            />

            <Marker position={route.start} icon={pin}>
              <Popup>Starting point</Popup>
            </Marker>

            <Marker position={route.end} icon={pin}>
              <Popup>Destination</Popup>
            </Marker>

           {route.routes.map((item, index) => {
  const isRecommended = index === route.recommendedIndex
  const isSelected = index === selectedRouteIndex

  return (
    <Polyline
      key={index}
      positions={item.coordinates}
      eventHandlers={{
        click: () => setSelectedRouteIndex(index)
      }}
      pathOptions={{
        color: isRecommended ? '#22c55e' : '#f97316',
        weight: isSelected ? 9 : isRecommended ? 7 : 5,
        opacity: isSelected ? 1 : 0.75
      }}
    />
  )
})}
          </MapContainer>

          <div className="route-cards">
            {route.routes.map((item, index) => (
              <button
                type="button"
                key={index}
                onClick={() => setSelectedRouteIndex(index)}
                className={`route-card ${
                  index === route.recommendedIndex ? 'recommended' : ''
                } ${index === selectedRouteIndex ? 'selected' : ''}`}
              >
                <strong>Route {index + 1}</strong>
                <span className="route-label">{routeLabel(index)}</span>
                <span>Distance: {item.distance.toFixed(2)} km</span>
                <span>Travel time: {item.duration} min</span>
                <span>
                  Estimated PM2.5: {item.average != null
                    ? `${item.average} µg/m³`
                    : 'Data unavailable'}
                </span>
                <span>Nearby stations: {item.count}</span>
              </button>
            ))}
          </div>

          <p className="map-notice">
            This is an approximate historical estimate, not a live or
            street-level measurement. Station positions are city-level, so
            routes within the same city usually cannot be compared. Alternative
            route availability depends on the routing service.
          </p>
        </>
      )}
    </div>
  )
}
