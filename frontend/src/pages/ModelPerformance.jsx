import { useEffect, useState } from 'react'
import { Activity, BrainCircuit, ChartLine } from 'lucide-react'
import {
  Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis
} from 'recharts'
import Stat from '../components/Stat'
import { API_URL } from '../api'
const BASELINE = 'Last reading'

const COLORS = {
  [BASELINE]: '#94a3b8',
  'GA-KELM': '#e8a34b',
  'BI-LSTM': '#8b78ed',
  Hybrid: '#08c8e8'
}

const improvement = (value, baseline) => {
  const percent = (1 - value / baseline) * 100
  return `${Math.abs(percent).toFixed(1)}% ${percent >= 0 ? 'better' : 'worse'} than last reading`
}

function ResultsTable({ title, note, models }) {
  return (
    <div className="panel">
      <div className="panel-heading">
        <div>
          <h2>{title}</h2>
          <p>{note}</p>
        </div>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Model</th><th>MSE</th><th>RMSE</th><th>MAE</th><th>R² Score</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(models).map(([name, result]) => (
              <tr key={name} className={name === 'Hybrid' ? 'cyan' : ''}>
                <td><b>{name}</b></td>
                <td>{result.MSE.toFixed(2)}</td>
                <td>{result.RMSE.toFixed(2)}</td>
                <td>{result.MAE.toFixed(2)}</td>
                <td>{result.R2.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export default function ModelPerformance() {
  const [metrics, setMetrics] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    fetch(`${API_URL}/model-metrics`)
      .then(res => {
        if (!res.ok) throw new Error('Model results are not available.')
        return res.json()
      })
      .then(setMetrics)
      .catch(err => setError(err.message))
  }, [])

  if (error) return <p>{error}</p>
  if (!metrics) return <p>Loading model results...</p>

  const { all_india: india, same_rows: same } = metrics
  const { Hybrid: hybrid, [BASELINE]: baseline } = india.models

  const chart = ['RMSE', 'MAE'].map(metric => ({
    metric,
    ...Object.fromEntries(
      Object.keys(COLORS).map(name => [name, Number(india.models[name][metric].toFixed(2))])
    )
  }))

  return (
    <div className="performance-page">

      <div className="stats-grid">
        <Stat title="Hybrid RMSE" value={hybrid.RMSE.toFixed(2)} subtitle={improvement(hybrid.RMSE, baseline.RMSE)} icon={<BrainCircuit />} />
        <Stat title="Hybrid MAE" value={hybrid.MAE.toFixed(2)} subtitle={improvement(hybrid.MAE, baseline.MAE)} icon={<Activity />} />
        <Stat title="Hybrid R² Score" value={hybrid.R2.toFixed(3)} subtitle="1.0 would be perfect" icon={<ChartLine />} />
      </div>

      <div className="panel">
        <div className="panel-heading">
          <div>
            <h2>Forecast Error, All India</h2>
            <p>Lower is better. &quot;Last reading&quot; simply repeats the previous value.</p>
          </div>
          <span className="unit-badge">µg/m³</span>
        </div>

        <ResponsiveContainer width="100%" height={330}>
          <BarChart data={chart}>
            <CartesianGrid strokeDasharray="3 3" stroke="#263650" />
            <XAxis dataKey="metric" stroke="#91a6c2" />
            <YAxis stroke="#91a6c2" />
            <Tooltip contentStyle={{ background: '#0d1829', border: '1px solid #263650' }} />
            <Legend />
            {Object.entries(COLORS).map(([name, color]) => (
              <Bar key={name} dataKey={name} fill={color} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>

      <ResultsTable
        title="All India Test"
        note={`${india.rows.toLocaleString('en-IN')} unseen readings from ${india.stations} stations. Gradient boosting is shown only for comparison.`}
        models={india.models}
      />

      <ResultsTable
        title="New Models Against the Old Ones"
        note={`The same ${same.rows.toLocaleString('en-IN')} test readings from ${same.stations} stations used for the first version.`}
        models={same.models}
      />

    </div>
  )
}
