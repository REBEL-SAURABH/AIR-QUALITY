import { useCallback, useEffect, useState } from 'react'
import {
  BrainCircuit, ChartLine, History, LayoutDashboard, Map, MapPin,
  Menu, RefreshCw, Route, Wind, X
} from 'lucide-react'
import {
  fetchHistory, fetchPrediction, fetchPredictions, fetchStations,
  predictionErrorMessage, wakeServer
} from './api'
import Analytics from './pages/Analytics'
import Dashboard from './pages/Dashboard'
import IndiaMap from './pages/IndiaMap'
import ModelPerformance from './pages/ModelPerformance'
import PredictionHistory from './pages/PredictionHistory'
import RoutePlanner from './pages/RoutePlanner'
import Stations from './pages/Stations'

const NAVIGATION = [
  { name: 'Dashboard', icon: LayoutDashboard },
  { name: 'Stations', icon: MapPin },
  { name: 'India Map', icon: Map },
  { name: 'Analytics', icon: ChartLine },
  { name: 'Model Performance', icon: BrainCircuit },
  { name: 'Route Planner', icon: Route },
  { name: 'Prediction History', icon: History }
]

export default function App() {
  const [page, setPage] = useState('Dashboard')
  const [menuOpen, setMenuOpen] = useState(false)
  const [stations, setStations] = useState([])
  const [station, setStation] = useState('BR001')
  const [history, setHistory] = useState({ station: null, rows: [] })
  const [reloads, setReloads] = useState(0)
  const [predictions, setPredictions] = useState([])
  const [prediction, setPrediction] = useState(null)
  const [loading, setLoading] = useState(true)
  const [isSlow, setIsSlow] = useState(false)
  const [predicting, setPredicting] = useState(false)
  const [error, setError] = useState('')

  // Loaded on its own: waiting for the slower station list could
  // overwrite a newer list with an old one
  const loadPredictions = useCallback(
    () => fetchPredictions().then(setPredictions).catch(() => {}),
    []
  )

  const loadStations = useCallback(
    () => fetchStations()
      .then(rows => {
        setStations(rows)

        // Keep the selected station unless it is not in the database
        setStation(current =>
          !rows.length || rows.some(item => item.stationId === current)
            ? current
            : rows[0].stationId
        )
      })
      .catch(() => setError('Backend connection failed. Check Node.js server.'))
      .finally(() => setLoading(false)),
    []
  )

  useEffect(() => {
    wakeServer()
    loadStations()
    loadPredictions()
  }, [loadStations, loadPredictions])

  useEffect(() => {
    // Ignore a slow response if another station was selected meanwhile
    let isCurrent = true

    fetchHistory(station)
      .then(rows => ({ station, rows }))
      .catch(() => ({ station, rows: [], failed: true }))
      .then(result => {
        if (isCurrent) setHistory(result)
      })

    return () => {
      isCurrent = false
    }
  }, [station, reloads])

  useEffect(() => {
    if (!loading && !predicting) return

    const timer = setTimeout(() => setIsSlow(true), 6000)
    return () => {
      clearTimeout(timer)
      setIsSlow(false)
    }
  }, [loading, predicting])

  const refresh = () => {
    setLoading(true)
    setError('')
    setReloads(count => count + 1)
    loadStations()
    loadPredictions()
  }

  const changeStation = id => {
    setStation(id)
    setPrediction(null)
  }

  const generatePrediction = async () => {
    setPredicting(true)
    setError('')

    try {
      const result = await fetchPrediction(station)
      setPrediction({ station, result })
      loadPredictions()
    } catch (err) {
      setError(`${station}: ${predictionErrorMessage(err)}`)
    } finally {
      setPredicting(false)
    }
  }

  // Only show results that belong to the selected station
  const isLoaded = history.station === station
  const readings = isLoaded ? history.rows : []
  const historyNote = !isLoaded
    ? 'Loading readings...'
    : history.failed
      ? 'Could not load the readings. Press Refresh to try again.'
      : 'No historical data available.'
  const forecast = prediction?.station === station ? prediction.result : null

  const openPage = name => {
    setPage(name)
    setMenuOpen(false)
  }

  return (
    <div className="app">

      <aside className={`sidebar ${menuOpen ? 'show' : ''}`}>
        <div className="logo">
          <div className="logo-icon"><Wind /></div>
          Air<span>Guard</span>
          <button
            className="close-menu"
            aria-label="Close menu"
            onClick={() => setMenuOpen(false)}
          >
            <X />
          </button>
        </div>

        <p className="menu-label">WORKSPACE</p>

        {NAVIGATION.map(({ name, icon: Icon }) => (
          <button
            key={name}
            className={`nav-item ${page === name ? 'active' : ''}`}
            onClick={() => openPage(name)}
          >
            <Icon size={18} />
            {name}
          </button>
        ))}

        <div className="sidebar-bottom">
          <div className="connection">
            <span className="online-dot" />
            <b>AirGuard System</b>
            <p>AI forecasting platform</p>
          </div>
          <small>Environmental Intelligence</small>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <button
            className="menu-toggle"
            aria-label="Open menu"
            onClick={() => setMenuOpen(true)}
          >
            <Menu />
          </button>
          <div className="breadcrumb">AirGuard <span>/</span> {page}</div>
          <button className="refresh-btn" onClick={refresh}>
            <RefreshCw size={16} /> Refresh
          </button>
        </header>

        <div className="content">
          {error && (
            <div className="error-message">
              {error}
              <button aria-label="Dismiss" onClick={() => setError('')}>×</button>
            </div>
          )}

          {isSlow && (
            <div className="notice" role="status">
              The server is waking up. This can take a minute or two after a quiet period.
            </div>
          )}

          <div className="page-heading">
            <div>
              <span className="eyebrow">AIR QUALITY INTELLIGENCE</span>
              <h1>{page}</h1>
              <p>Explore past air pollution and AI-powered PM2.5 forecasts.</p>
            </div>
            <div className="dataset-tag">
              <span className="online-dot" /> India Historical Dataset
            </div>
          </div>

          {page === 'Dashboard' && (
            <Dashboard
              stations={stations}
              station={station}
              onStationChange={changeStation}
              history={readings}
              historyNote={historyNote}
              loading={loading}
              prediction={forecast}
              predicting={predicting}
              onPredict={generatePrediction}
              onViewStations={() => openPage('Stations')}
            />
          )}

          {page === 'Stations' && (
            <Stations
              stations={stations}
              station={station}
              onSelect={id => {
                changeStation(id)
                openPage('Dashboard')
              }}
            />
          )}

          {page === 'India Map' && <IndiaMap />}

          {page === 'Analytics' && (
            <Analytics
              stations={stations}
              station={station}
              onStationChange={changeStation}
              history={readings}
              historyNote={historyNote}
            />
          )}

          {page === 'Model Performance' && <ModelPerformance />}
          {page === 'Route Planner' && <RoutePlanner />}

          {page === 'Prediction History' && (
            <PredictionHistory
              predictions={predictions}
              stations={stations}
              onRefresh={refresh}
            />
          )}

          <footer>
            <span>AirGuard · AI Air Quality Forecasting</span>
            <span>
              Data: CPCB, via{' '}
              <a href="https://www.kaggle.com/datasets/abhisheksjha/time-series-air-quality-data-of-india-2010-2023">Abhishek S Jha on Kaggle</a>{' '}
              (<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>)
            </span>
            <span>Research prototype · Historical data, not live sensor data</span>
          </footer>
        </div>
      </main>
    </div>
  )
}
