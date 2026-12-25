
import { useCallback, useEffect, useState } from 'react'
import axios from 'axios'
import IndiaMap from './components/IndiaMap'
import RoutePlanner from './components/RoutePlanner'
import {
  Activity, Wind, MapPin, BrainCircuit, Database,
  History, RefreshCw, LayoutDashboard, ChartLine,
  Search, Map, Menu, X,
  Route
} from 'lucide-react'

import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  BarChart,
  Bar,
  Legend
} from 'recharts'


const api = axios.create({
  baseURL: 'http://localhost:5000/api'
})

const format = value =>
  Number.isFinite(Number(value)) ? Number(value).toFixed(2) : '—'

const fetchDashboard = async () => {
  const [stations, predictions] = await Promise.all([
    api.get('/stations'),
    api.get('/predictions').catch(() => ({ data: [] }))
  ])

  return { stations: stations.data.stations, predictions: predictions.data }
}

const fetchHistory = async station => {
  const { data } = await api.get(
    `/stations/${encodeURIComponent(station)}/history`
  )

  return data.records
    .map(item => ({
      date: new Date(item.timestamp).toLocaleString('en-IN', {
        day: 'numeric', month: 'short', year: 'numeric', hour: 'numeric'
      }),
      pm: Number(item.pm25)
    }))
    .filter(item => Number.isFinite(item.pm))
}

const predictionErrorMessage = body => {
  if (!body?.error) return 'Prediction failed. Check that the backend is running.'

  if (body.requiredRecords) {
    return `${body.error}: ${body.availableRecords} available, ${body.requiredRecords} needed.`
  }

  return typeof body.details === 'string'
    ? `${body.error}: ${body.details}`
    : body.error
}

export default function App() {
  const [page, setPage] = useState('Dashboard')
  const [stations, setStations] = useState([])
  const [station, setStation] = useState('AP007')
  const [history, setHistory] = useState([])
  const [predictions, setPredictions] = useState([])
  const [prediction, setPrediction] = useState(null)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [search, setSearch] = useState('')
  const [menuOpen, setMenuOpen] = useState(false)

  const loadDashboard = useCallback(
    () => fetchDashboard()
      .then(({ stations: stationData, predictions: predictionData }) => {
        setStations(stationData)
        setPredictions(predictionData)

        // Keep the selected station unless it is not in the database
        setStation(current =>
          !stationData.length ||
          stationData.some(item => item.stationId === current)
            ? current
            : stationData[0].stationId
        )
      })
      .catch(() => {
        setError('Backend connection failed. Check Node.js server.')
      })
      .finally(() => setLoading(false)),
    []
  )

  const refresh = () => {
    setLoading(true)
    setError('')
    return loadDashboard()
  }

  const generatePrediction = async () => {
    if (!station) return

    setBusy(true)
    setError('')

    try {
      const { data } = await api.get(
        `/predict/station/${encodeURIComponent(station)}`
      )

      setPrediction(
        data.prediction?.prediction ||
        data.prediction ||
        data
      )

      await refresh()
    } catch (err) {
      setError(predictionErrorMessage(err.response?.data))
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    loadDashboard()
  }, [loadDashboard])

  useEffect(() => {
    // Ignore a slow response if another station was selected meanwhile
    let isCurrent = true

    fetchHistory(station)
      .catch(() => [])
      .then(rows => {
        if (isCurrent) setHistory(rows)
      })

    return () => {
      isCurrent = false
    }
  }, [station])

  const totalRecords = stations.reduce(
    (total, item) =>
      total + Number(item.totalRecords || 0),
    0
  )

  const filteredStations = stations.filter(item =>
    String(item.stationId || item._id)
      .toLowerCase()
      .includes(search.toLowerCase())
  )

  const navigation = [
  { name: 'Dashboard', icon: LayoutDashboard },
  { name: 'Stations', icon: MapPin },
  { name: 'India Map', icon: Map },
  { name: 'Analytics', icon: ChartLine },
  { name: 'Model Performance', icon: BrainCircuit },
  { name: 'Route Planner', icon: Route },
  { name: 'Prediction History', icon: History }
]

  return (
    <div className="app">

      <aside className={`sidebar ${menuOpen ? 'show' : ''}`}>

        <div className="logo">
          <div className="logo-icon"><Wind /></div>
          Air<span>Guard</span>

          <button className="close-menu" onClick={() => setMenuOpen(false)}>
            <X />
          </button>
        </div>

        <p className="menu-label">WORKSPACE</p>

        {navigation.map(item => {
          const Icon = item.icon

          return (
            <button
              key={item.name}
              className={`nav-item ${page === item.name ? 'active' : ''}`}
              onClick={() => {
                setPage(item.name)
                setMenuOpen(false)
              }}
            >
              <Icon size={18} />
              {item.name}
            </button>
          )
        })}

        <div className="sidebar-bottom">
          <div className="connection">
            <span className="online-dot" />
            <b>AirGuard System</b>
            <p>AI monitoring platform</p>
          </div>
          <small>Environmental Intelligence</small>
        </div>

      </aside>

      <main className="main">

        <header className="topbar">

          <button className="menu-toggle" onClick={() => setMenuOpen(true)}>
            <Menu />
          </button>

          <div className="breadcrumb">
            AirGuard <span>/</span> {page}
          </div>

          <button className="refresh-btn" onClick={refresh}>
            <RefreshCw size={16} /> Refresh
          </button>

        </header>

        <div className="content">

          {error && (
            <div className="error-message">
              {error}
              <button onClick={() => setError('')}>×</button>
            </div>
          )}

          <div className="page-heading">
            <div>
              <span className="eyebrow">AIR QUALITY INTELLIGENCE</span>
              <h1>{page}</h1>
              <p>Monitor air pollution and AI-powered PM2.5 forecasting.</p>
            </div>
            <div className="dataset-tag">
              <span className="online-dot" /> India Historical Dataset
            </div>
          </div>

          {page === 'Dashboard' && (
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
                    <p>Generate pollution forecast using hybrid AI model.</p>
                  </div>
                  <span className="model-badge">HYBRID AI</span>
                </div>

                <div className="prediction-controls">

                  <select
                    value={station}
                    onChange={e => {
                      setStation(e.target.value)
                      setPrediction(null)
                    }}
                  >
                    {stations.map(item => {
                      const id = item.stationId || item._id

                      return (
                        <option key={id} value={id}>{id}</option>
                      )
                    })}
                  </select>

                  <button
                    className="primary-btn"
                    onClick={generatePrediction}
                    disabled={busy || !station}
                  >
                    <Activity size={17} />
                    {busy ? 'Generating...' : 'Generate Prediction'}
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
                    description="Optimized ensemble prediction"
                    featured
                  />

                </div>

                {prediction && (
                  <div className="success-message">
                    Prediction generated successfully.
                  </div>
                )}

              </div>

              <div className="dashboard-grid">

                <div className="panel">
                  <div className="panel-heading">
                    <div>
                      <h2><ChartLine /> Historical PM2.5 Trend</h2>
                      <p>Station: {station}</p>
                    </div>
                    <span className="unit-badge">µg/m³</span>
                  </div>

                  <PollutionChart data={history} />
                </div>

                <div className="panel air-card">
                  <h2><Wind /> Air Quality Snapshot</h2>
                  <p>Latest available PM2.5 observation</p>

                  <div className="air-value">
                    {history.length
                      ? format(history[history.length - 1].pm)
                      : '—'}
                  </div>

                  <span>µg/m³</span>

                  <div className="air-note">
                    Selected station: {station}
                    {history.length > 0 && (
                      <><br />Observed: {history[history.length - 1].date}</>
                    )}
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
                    <p>Recently imported stations</p>
                  </div>

                  <button
                    className="link-btn"
                    onClick={() => setPage('Stations')}
                  >
                    View all →
                  </button>
                </div>

                <StationTable
                  stations={stations.slice(0, 6)}
                  selected={station}
                  onSelect={id => setStation(id)}
                />

              </div>
            </>
          )}

          {page === 'India Map' && (
  <IndiaMap />
)}

{page === 'Route Planner' && <RoutePlanner />}

          {page === 'Stations' && (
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

              <StationTable
                stations={filteredStations}
                selected={station}
                onSelect={id => {
                  setStation(id)
                  setPage('Dashboard')
                }}
              />

            </div>
          )}

          {page === 'Analytics' && (
            <div className="panel">

              <div className="panel-heading">
                <div>
                  <h2><ChartLine /> Pollution Analytics</h2>
                  <p>Historical PM2.5 observations</p>
                </div>

                <select
                  value={station}
                  onChange={e => setStation(e.target.value)}
                >
                  {stations.map(item => {
                    const id = item.stationId || item._id
                    return <option key={id} value={id}>{id}</option>
                  })}
                </select>
              </div>

              <PollutionChart data={history} tall />

              <div className="analytics-stats">
                <Stat
                  icon={<Database />}
                  title="Records Plotted"
                  value={history.length}
                />
                <Stat
                  icon={<Activity />}
                  title="Latest PM2.5"
                  value={
                    history.length
                      ? format(history[history.length - 1].pm)
                      : '—'
                  }
                />
                <Stat
                  icon={<MapPin />}
                  title="Selected Station"
                  value={station}
                />
              </div>

            </div>
          )}

          {page === 'Prediction History' && (
            <div className="panel">

              <div className="panel-heading">
                <div>
                  <h2><History /> Prediction History</h2>
                  <p>Previously generated forecasts</p>
                </div>
                <button className="refresh-btn" onClick={refresh}>
                  <RefreshCw size={15} />
                </button>
              </div>

              <PredictionTable predictions={predictions} />

            </div>
          )}


{page === 'Model Performance' && (
  <div className="performance-page">

    <div className="stats-grid">
      <Stat title="Best RMSE" value="20.5996" subtitle="Hybrid Model" icon={<BrainCircuit />} />
      <Stat title="Best MAE" value="9.2097" subtitle="Hybrid Model" icon={<Activity />} />
      <Stat title="R² Score" value="0.7903" subtitle="Hybrid Model" icon={<ChartLine />} />
    </div>

    <div className="panel">
      <div className="panel-heading">
        <div>
          <h2>Model Error Comparison</h2>
          <p>Lower RMSE, MAE and MSE indicate better performance</p>
        </div>
      </div>

      <ResponsiveContainer width="100%" height={330}>
        <BarChart data={[
          { metric: 'RMSE', GA_KELM: 23.0534, BI_LSTM: 20.9230, Hybrid: 20.5996 },
          { metric: 'MAE', GA_KELM: 10.3592, BI_LSTM: 9.5827, Hybrid: 9.2097 },
          { metric: 'MSE', GA_KELM: 531.4584, BI_LSTM: 437.7735, Hybrid: 424.3443 }
        ]}>
          <CartesianGrid strokeDasharray="3 3" stroke="#263650" />
          <XAxis dataKey="metric" stroke="#91a6c2" />
          <YAxis stroke="#91a6c2" />
          <Tooltip />
          <Legend />
          <Bar dataKey="GA_KELM" fill="#e8a34b" />
          <Bar dataKey="BI_LSTM" fill="#8b78ed" />
          <Bar dataKey="Hybrid" fill="#08c8e8" />
        </BarChart>
      </ResponsiveContainer>
    </div>

    <div className="panel">
      <h2>Detailed Model Evaluation</h2>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>MSE</th>
              <th>RMSE</th>
              <th>MAE</th>
              <th>R² Score</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>GA-KELM</td>
              <td>531.4584</td>
              <td>23.0534</td>
              <td>10.3592</td>
              <td>0.7374</td>
            </tr>
            <tr>
              <td>BI-LSTM</td>
              <td>437.7735</td>
              <td>20.9230</td>
              <td>9.5827</td>
              <td>0.7837</td>
            </tr>
            <tr className="cyan">
              <td><b>Hybrid</b></td>
              <td>424.3443</td>
              <td>20.5996</td>
              <td>9.2097</td>
              <td>0.7903</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="performance-note">
        Evaluation performed on 39,056 test records from 20 selected stations.
      </p>
    </div>

  </div>
)}


          <footer>
            <span>AirGuard · AI Air Quality Forecasting</span>
            <span>Research prototype · Historical data, not live sensor data</span>
          </footer>

        </div>
      </main>
    </div>
  )
}

function Stat({ icon, title, value, subtitle }) {
  return (
    <div className="stat-card">
      <div className="stat-top">
        <span>{title}</span>
        <div className="stat-icon">{icon}</div>
      </div>
      <strong>{value}</strong>
      <small>{subtitle}</small>
    </div>
  )
}

function PredictionCard({ title, value, description, featured }) {
  return (
    <div className={`prediction-card ${featured ? 'featured' : ''}`}>
      <span>{title}</span>
      <strong>
        {value == null ? '—' : format(value)}
        <small> µg/m³</small>
      </strong>
      <p>{description}</p>
    </div>
  )
}

function PollutionChart({ data, tall }) {
  if (!data.length) {
    return <div className="empty-chart">No historical data available.</div>
  }

  return (
    <div className={`chart ${tall ? 'chart-tall' : ''}`}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data.slice(-100)}>
          <defs>
            <linearGradient id="pmFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#08c8e8" stopOpacity={0.35} />
              <stop offset="100%" stopColor="#08c8e8" stopOpacity={0} />
            </linearGradient>
          </defs>
          <CartesianGrid stroke="#263650" strokeDasharray="4 4" />
          <XAxis dataKey="date" tick={{ fill: '#91a6c2', fontSize: 10 }} />
          <YAxis tick={{ fill: '#91a6c2', fontSize: 10 }} />
          <Tooltip />
          <Area
            type="monotone"
            dataKey="pm"
            name="PM2.5"
            stroke="#08c8e8"
            strokeWidth={2}
            fill="url(#pmFill)"
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  )
}

function StationTable({ stations, selected, onSelect }) {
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
          {stations.map((item, index) => {
            const id = item.stationId || item._id || index

            return (
              <tr key={id}>
                <td><b>{id}</b></td>
                <td>{item.totalRecords?.toLocaleString('en-IN') ?? '—'}</td>
                <td>
                  {item.latestDate
                    ? new Date(item.latestDate).toLocaleDateString('en-IN')
                    : '—'}
                </td>
                <td><span className="available">● Available</span></td>
                <td>
                  <button
                    className="small-btn"
                    onClick={() => onSelect(id)}
                  >
                    {selected === id ? 'Selected' : 'View'}
                  </button>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}


function PredictionTable({ predictions }) {
  if (!predictions.length) {
    return <div className="empty-chart">No predictions saved yet.</div>
  }

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Station</th>
            <th>Model</th>
            <th>Predicted PM2.5</th>
            <th>Prediction Date</th>
          </tr>
        </thead>

        <tbody>
          {predictions.map((item, index) => (
            <tr key={item._id || index}>
              <td><b>{item.stationId || '—'}</b></td>

              <td>{item.model || '—'}</td>

              <td className="cyan">
                {item.predictedPM25 != null
                  ? `${format(item.predictedPM25)} µg/m³`
                  : '—'}
              </td>

              <td>
                {item.predictionTime
                  ? new Date(item.predictionTime).toLocaleString('en-IN')
                  : '—'}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

