import { formatDate } from '../format'

export default function StationTable({ stations, selected, onSelect }) {
  if (!stations.length) {
    return <div className="empty-chart">No stations found.</div>
  }

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Station ID</th>
            <th>Records</th>
            <th>Latest Date</th>
            <th>Status</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody>
          {stations.map(({ stationId, totalRecords, latestDate }) => (
            <tr key={stationId}>
              <td><b>{stationId}</b></td>
              <td>{totalRecords.toLocaleString('en-IN')}</td>
              <td>{formatDate(latestDate)}</td>
              <td><span className="available">● Available</span></td>
              <td>
                <button className="small-btn" onClick={() => onSelect(stationId)}>
                  {selected === stationId ? 'Selected' : 'View'}
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
