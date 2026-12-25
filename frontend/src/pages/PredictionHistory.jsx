import { History, RefreshCw } from 'lucide-react'
import { formatDateTime, formatHour, formatNumber, stationName } from '../format'

export default function PredictionHistory({ predictions, stations, onRefresh }) {
  const byId = new Map(stations.map(item => [item.stationId, item]))

  return (
    <div className="panel">
      <div className="panel-heading">
        <div>
          <h2><History /> Prediction History</h2>
          <p>Previously generated forecasts</p>
        </div>
        <button className="refresh-btn" aria-label="Refresh" onClick={onRefresh}>
          <RefreshCw size={15} />
        </button>
      </div>

      {predictions.length === 0 ? (
        <div className="empty-chart">No predictions saved yet.</div>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Station</th>
                <th>Model</th>
                <th>Predicted PM2.5</th>
                <th>Forecast For</th>
                <th>Created</th>
              </tr>
            </thead>
            <tbody>
              {predictions.map(item => (
                <tr key={item._id}>
                  <td><b>{stationName(byId.get(item.stationId) || item)}</b></td>
                  <td>{item.model}</td>
                  <td className="cyan">{formatNumber(item.predictedPM25)} µg/m³</td>
                  <td>{formatHour(item.forecastFor)}</td>
                  <td>{formatDateTime(item.predictionTime)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
