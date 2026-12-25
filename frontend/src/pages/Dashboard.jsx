import { Activity, BrainCircuit, ChartLine, Database, MapPin, Wind } from 'lucide-react'
import PollutionChart from '../components/PollutionChart'
import Stat from '../components/Stat'
import StationSelect from '../components/StationSelect'
import StationTable from '../components/StationTable'
import { formatHour, formatNumber, stationName } from '../format'

function PredictionCard({ title, value, description, featured }) {
  return (
    <div className={`prediction-card ${featured ? 'featured' : ''}`}>
      <span>{title}</span>
      <strong>
        {formatNumber(value)}
        <small> µg/m³</small>
      </strong>
      <p>{description}</p>
    </div>
  )
}

export default function Dashboard({
  stations, station, onStationChange, history, historyNote, loading,
  prediction, predicting, onPredict, onViewStations
}) {
  const totalRecords = stations.reduce((sum, item) => sum + item.totalRecords, 0)
  const latest = history.at(-1)
  const name = stationName(
    stations.find(item => item.stationId === station) || { stationId: station }
  )

  return (
    <>
      <div className="stats-grid">
        <Stat
          icon={<MapPin />}
          title="Monitoring Stations"
          value={loading ? '...' : stations.length}
          subtitle="Available stations"
        />
        <Stat
          icon={<Database />}
          title="Historical Records"
          value={loading ? '...' : totalRecords.toLocaleString('en-IN')}
          subtitle="Database records"
        />
        <Stat
          icon={<BrainCircuit />}
          title="Prediction Models"
          value="03"
          subtitle="GA-KELM · BI-LSTM · Hybrid"
        />
      </div>

      <div className="panel prediction-panel">
        <div className="panel-heading">
          <div>
            <h2><Activity /> PM2.5 Prediction</h2>
            <p>Forecast the next hour with the hybrid AI model.</p>
          </div>
          <span className="model-badge">HYBRID AI</span>
        </div>

        <div className="prediction-controls">
          <StationSelect stations={stations} value={station} onChange={onStationChange} />
          <button
            className="primary-btn"
            onClick={onPredict}
            disabled={predicting || !stations.length}
          >
            <Activity size={17} />
            {predicting ? 'Generating...' : 'Generate Prediction'}
          </button>
        </div>

        <div className="prediction-grid">
          <PredictionCard
            title="GA-KELM"
            value={prediction?.ga_kelm_prediction}
            description="Genetic Algorithm optimized KELM"
          />
          <PredictionCard
            title="BI-LSTM"
            value={prediction?.bilstm_prediction}
            description="Bidirectional LSTM model"
          />
          <PredictionCard
            title="HYBRID MODEL"
            value={prediction?.hybrid_prediction}
            description="Weighted average of both models"
            featured
          />
        </div>

        {prediction && (
          <div className="success-message">
            Forecast for {formatHour(prediction.forecast_for)}, one hour after the latest reading.
          </div>
        )}
      </div>

      <div className="dashboard-grid">
        <div className="panel">
          <div className="panel-heading">
            <div>
              <h2><ChartLine /> Historical PM2.5 Trend</h2>
              <p>Station: {name}</p>
            </div>
            <span className="unit-badge">µg/m³</span>
          </div>
          <PollutionChart data={history} emptyNote={historyNote} />
        </div>

        <div className="panel air-card">
          <h2><Wind /> Air Quality Snapshot</h2>
          <p>Latest available PM2.5 observation</p>
          <div className="air-value">{formatNumber(latest?.pm)}</div>
          <span>µg/m³</span>
          <div className="air-note">
            Selected station: {name}
            {latest && <><br />Observed: {formatHour(latest.time)}</>}
          </div>
          <small>
            Historical PM2.5 reading. This is not an official CPCB AQI calculation.
          </small>
        </div>
      </div>

      <div className="panel">
        <div className="panel-heading">
          <div>
            <h2><MapPin /> Monitoring Stations</h2>
            <p>First {Math.min(6, stations.length)} of {stations.length} stations</p>
          </div>
          <button className="link-btn" onClick={onViewStations}>View all →</button>
        </div>
        <StationTable
          stations={stations.slice(0, 6)}
          selected={station}
          onSelect={onStationChange}
        />
      </div>
    </>
  )
}
