import {
  Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis
} from 'recharts'
import { formatHour } from '../format'

export default function PollutionChart({ data, tall }) {
  if (!data.length) {
    return <div className="empty-chart">No historical data available.</div>
  }

  return (
    <div className={`chart ${tall ? 'chart-tall' : ''}`}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data}>
          <defs>
            <linearGradient id="pmFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#08c8e8" stopOpacity={0.35} />
              <stop offset="100%" stopColor="#08c8e8" stopOpacity={0} />
            </linearGradient>
          </defs>
          <CartesianGrid stroke="#263650" strokeDasharray="4 4" />
          <XAxis
            dataKey="time"
            tickFormatter={formatHour}
            tick={{ fill: '#91a6c2', fontSize: 10 }}
          />
          <YAxis tick={{ fill: '#91a6c2', fontSize: 10 }} />
          <Tooltip
            labelFormatter={formatHour}
            contentStyle={{ background: '#0d1829', border: '1px solid #263650' }}
          />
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
