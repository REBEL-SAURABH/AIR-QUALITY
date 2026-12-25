import { useState } from 'react'
import { MapPin, Search } from 'lucide-react'
import StationTable from '../components/StationTable'

export default function Stations({ stations, station, onSelect }) {
  const [search, setSearch] = useState('')

  const matches = stations.filter(({ stationId }) =>
    stationId.toLowerCase().includes(search.trim().toLowerCase())
  )

  return (
    <div className="panel">
      <div className="panel-heading">
        <div>
          <h2><MapPin /> All Monitoring Stations</h2>
          <p>{stations.length} stations in the database</p>
        </div>
        <div className="search-box">
          <Search size={16} />
          <input
            placeholder="Search station..."
            value={search}
            onChange={e => setSearch(e.target.value)}
          />
        </div>
      </div>
      <StationTable stations={matches} selected={station} onSelect={onSelect} />
    </div>
  )
}
