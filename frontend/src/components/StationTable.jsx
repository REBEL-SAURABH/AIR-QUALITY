import { formatDate, stationName } from '../format'

export default function StationTable({ stations, selected, onSelect }) {
  if (!stations.length) {
    return <div className="empty-chart">No stations found.</div>
  }

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Station</th>
            <th>State</th>
            <th>Records</th>
            <th>Latest Date</th>
            <th>Status</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody>
          {stations.map(station => (
            <tr key={station.stationId}>
              <td><b>{stationName(station)}</b></td>
              <td>{station.state || '—'}</td>
              <td>{station.totalRecords.toLocaleString('en-IN')}</td>
              <td>{formatDate(station.latestDate)}</td>
              <td><span className="available">● Available</span></td>
              <td>
                <button className="small-btn" onClick={() => onSelect(station.stationId)}>
                  {selected === station.stationId ? 'Selected' : 'View'}
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
