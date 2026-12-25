export default function StationSelect({ stations, value, onChange }) {
  return (
    <select
      aria-label="Station"
      value={value}
      onChange={e => onChange(e.target.value)}
    >
      {stations.map(({ stationId }) => (
        <option key={stationId} value={stationId}>{stationId}</option>
      ))}
    </select>
  )
}
