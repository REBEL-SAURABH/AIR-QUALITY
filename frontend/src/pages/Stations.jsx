import { useState } from 'react'
import { MapPin, Search } from 'lucide-react'
import StationTable from '../components/StationTable'
import { matchesSearch } from '../format'

export default function Stations({ stations, station, onSelect }) {
  const [search, setSearch] = useState('')

  const matches = stations.filter(station => matchesSearch(station, search))

  return (
    <div className="panel">
      <div className="panel-heading">
        <div>
          <h2><MapPin /> All Monitoring Stations</h2>
          <p>Showing {matches.length} of {stations.length} stations</p>
        </div>
        <div className="search-box">
          <Search size={16} />
          <input
            placeholder="Search city, state or station ID..."
            value={search}
            onChange={e => setSearch(e.target.value)}
          />
        </div>
      </div>
      <StationTable stations={matches} selected={station} onSelect={onSelect} />
    </div>
  )
}
