import { Activity, ChartLine, Database, MapPin } from 'lucide-react'
import PollutionChart from '../components/PollutionChart'
import Stat from '../components/Stat'
import StationSelect from '../components/StationSelect'
import { formatNumber } from '../format'

export default function Analytics({
  stations, station, onStationChange, history, historyNote
}) {
  return (
    <div className="panel">
      <div className="panel-heading">
        <div>
          <h2><ChartLine /> Pollution Analytics</h2>
          <p>Historical PM2.5 observations</p>
        </div>
        <StationSelect stations={stations} value={station} onChange={onStationChange} />
      </div>

      <PollutionChart data={history} emptyNote={historyNote} tall />

      <div className="analytics-stats">
        <Stat icon={<Database />} title="Records Plotted" value={history.length} />
        <Stat icon={<Activity />} title="Latest PM2.5" value={formatNumber(history.at(-1)?.pm)} />
        <Stat icon={<MapPin />} title="Selected Station" value={station} />
      </div>
    </div>
  )
}
