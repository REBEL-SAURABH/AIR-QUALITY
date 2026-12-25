
import { useState } from 'react'
import {
  MapContainer,
  TileLayer,
  Marker,
  Popup,
  Polyline
} from 'react-leaflet'
import 'leaflet/dist/leaflet.css'

const API = 'http://localhost:5000/api'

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

function calculateExposure(routeCoordinates, stations) {
  const nearby = stations
    .filter(s => s.pm25 != null && Number.isFinite(Number(s.pm25)))
    .map(station => {
      const distance = Math.min(
        ...routeCoordinates.map(point =>
          haversine(point, [station.latitude, station.longitude])
        )
      )

      return { ...station, distance }
    })
    .filter(s => s.distance <= 5)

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
  const [origin, setOrigin] = useState('')
  const [destination, setDestination] = useState('')
  const [loading, setLoading] = useState(false)
  const [route, setRoute] = useState(null)
  const [error, setError] = useState('')
  const [selectedRouteIndex, setSelectedRouteIndex] = useState(null)
  const selectedRoute =
  route?.routes?.[selectedRouteIndex ?? route.bestRouteIndex] ?? null

  
  const geocode = async place => {
    const response = await fetch(
      `https://nominatim.openstreetmap.org/search?format=json&limit=1&q=${encodeURIComponent(place + ', India')}`
    )

    if (!response.ok) throw new Error('Location search failed')

    const data = await response.json()
    if (!data.length) throw new Error(`Location not found: ${place}`)

    return [Number(data[0].lat), Number(data[0].lon)]
  }

  const findRoute = async e => {
    e.preventDefault()
    setLoading(true)
    setError('')
    setRoute(null)

    try {
      const [start, end, stationResponse] = await Promise.all([
        geocode(origin),
        geocode(destination),
        fetch(`${API}/station-locations`)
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
          distance: (candidate.distance / 1000).toFixed(2),
          duration: Math.round(candidate.duration / 60),
          ...exposure
        }
      })

      // Prefer the route with the lowest estimated PM2.5.
      // If no route has nearby readings, use the shortest route.
      const routesWithData = candidates.filter(r => r.average != null)

const bestRoute = routesWithData.length
  ? routesWithData.reduce((best, current) =>
      current.average < best.average ? current : best
    )
  : null

const shortestRoute = candidates.length
  ? candidates.reduce((best, current) =>
      Number(current.distance) < Number(best.distance) ? current : best
    )
  : null

setRoute({
  start,
  end,
  routes: candidates,
  bestRouteIndex: bestRoute ? candidates.indexOf(bestRoute) : -1,
  fallbackRouteIndex: shortestRoute ? candidates.indexOf(shortestRoute) : -1,
  alternativesChecked: candidates.length
})

setSelectedRouteIndex(
  bestRoute
    ? candidates.indexOf(bestRoute)
    : shortestRoute
      ? candidates.indexOf(shortestRoute)
      : null
)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="route-planner">
      <h2>AI-Powered Low-Pollution Route Planner</h2>
      <p>Route selection based on available historical monitoring data.</p>

      <form onSubmit={findRoute} className="route-form">
        <input
          value={origin}
          onChange={e => setOrigin(e.target.value)}
          placeholder="Starting location"
          required
        />

        <input
          value={destination}
          onChange={e => setDestination(e.target.value)}
          placeholder="Destination"
          required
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
      <h3>
        {selectedRouteIndex === route.bestRouteIndex
          ? 'Lowest Pollution Route'
          : 'Selected Alternative Route'}
      </h3>

      <p>Distance: {Number(selectedRoute.distance).toFixed(2)} km</p>

      <p>
        Estimated driving time: 
        {(Number(selectedRoute.duration) / 60).toFixed(0)} minutes
      </p>

      <p>Routes checked: {route.alternativesChecked}</p>

      {selectedRoute.average != null ? (
        <>
          <h3>
            Estimated nearby PM2.5: {selectedRoute.average} µg/m³
          </h3>
          <p>
            Based on {selectedRoute.count} monitoring stations within
            approximately 5 km of the route.
          </p>
        </>
      ) : (
        <p>No nearby historical monitoring readings available for this route.</p>
      )}
    </>
  )}
</div>

          <MapContainer
            center={route.start}
            zoom={7}
            scrollWheelZoom
            style={{ height: '500px', width: '100%', borderRadius: '12px' }}
          >
            <TileLayer
              attribution='&copy; OpenStreetMap contributors'
              url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
            />

            <Marker position={route.start}>
              <Popup>Starting point</Popup>
            </Marker>

            <Marker position={route.end}>
              <Popup>Destination</Popup>
            </Marker>

           {route.routes.map((item, index) => {
  const isBest = index === route.bestRouteIndex
  const isSelected = index === selectedRouteIndex

  return (
    <Polyline
      key={index}
      positions={item.coordinates}
      eventHandlers={{
        click: () => setSelectedRouteIndex(index)
      }}
      pathOptions={{
        color: isBest ? '#22c55e' : '#ef4444',
        weight: isSelected ? 9 : isBest ? 7 : 5,
        opacity: isSelected ? 1 : 0.75
      }}
    />
  )
})}
          </MapContainer>


           {route.routes && (
  <div className="mt-6 grid grid-cols-1 md:grid-cols-2 gap-4">
    {route.routes.map((item, index) => {
      const isBest = index === route.bestRouteIndex;

      return (
        <div
          key={index}
          onClick={() => setSelectedRouteIndex(index)}
          className={`rounded-xl border-2 p-4 ${
            isBest
              ? 'border-green-500 bg-green-50'
              : 'border-red-400 bg-red-50'
          }`}
        >
          <div className="flex justify-between items-center mb-3">
            <h3 className="font-bold text-lg">
              Route {index + 1}
            </h3>

            <span className={`text-sm font-semibold ${
              isBest ? 'text-green-700' : 'text-red-600'
            }`}>
              {isBest ? 'Lowest Estimated Pollution' : 'Alternative Route'}
            </span>
          </div>

          <p>Distance: {Number(item.distance).toFixed(2)} km</p>
          <p>Travel Time: {item.duration} min</p>

          <p>
            Estimated PM2.5: {
              item.average != null
                ? `${item.average} µg/m³`
                : 'Data unavailable'
            }
          </p>

          <p>Nearby Stations: {item.count ?? 0}</p>
        </div>
      );
    })}
  </div>
)}

          <p className="map-notice">
            This is an approximate historical pollution-exposure estimate,
            not a live or street-level pollution measurement. Alternative
            route availability depends on the routing service.
          </p>
        </>
      )}
    </div>
  )
}
