// Place search in India with Photon (OpenStreetMap data), which is made for
// search-as-you-type. It is a free shared service, so results are cached.
const PHOTON_URL = 'https://photon.komoot.io/api/'
const INDIA_BOX = '68,6,98,37.5'
const MAX_RESULTS = 6

const cache = new Map()

// Cities and towns first, then other settlements, then landmarks
const rank = ({ osm_key: key, osm_value: value }) => {
  if (key !== 'place') return 3
  if (value === 'city') return 0
  return value === 'town' ? 1 : 2
}

// Areas and lines have no single useful point: the middle of a district,
// for example, can be far from the city it is named after
const isUsable = ({ countrycode, name, osm_key: key, osm_value: value }) =>
  countrycode === 'IN' && name &&
  !['boundary', 'highway', 'waterway', 'route'].includes(key) &&
  !(key === 'railway' && !['station', 'halt'].includes(value)) &&
  !(key === 'place' && ['state', 'region', 'district', 'county'].includes(value))

const toPlace = ({ properties, geometry }) => {
  const { name, city, county, state } = properties
  const parts = rank(properties) < 2
    ? [name, state]
    : [name, city || county, state]
  const [longitude, latitude] = geometry.coordinates

  return {
    label: [...new Set(parts.filter(Boolean))].join(', '),
    position: [latitude, longitude]
  }
}

export const searchPlaces = async (text, signal) => {
  const query = text.trim().toLowerCase()
  if (cache.has(query)) return cache.get(query)

  const params = new URLSearchParams({
    q: query, lang: 'en', limit: 20, bbox: INDIA_BOX
  })
  const response = await fetch(`${PHOTON_URL}?${params}`, { signal })
  if (!response.ok) throw new Error('Location search failed')

  const { features } = await response.json()

  const places = features
    .filter(({ properties }) => isUsable(properties))
    .sort((a, b) => rank(a.properties) - rank(b.properties))
    .map(toPlace)

  const labels = new Set()
  const unique = places.filter(({ label }) =>
    !labels.has(label) && labels.add(label)
  ).slice(0, MAX_RESULTS)

  cache.set(query, unique)
  return unique
}
