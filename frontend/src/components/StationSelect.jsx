import { stationName } from '../format'

export default function StationSelect({ stations, value, onChange }) {
  // One group per state, each sorted by city
  const groups = new Map()
  for (const station of stations) {
    const state = station.state || 'Other'
    groups.set(state, [...(groups.get(state) || []), station])
  }
  const states = [...groups.keys()].sort()

  return (
    <select
      aria-label="Station"
      value={value}
      onChange={e => onChange(e.target.value)}
    >
      {states.map(state => (
        <optgroup key={state} label={state}>
          {groups.get(state)
            .map(station => ({ id: station.stationId, name: stationName(station) }))
            .sort((a, b) => a.name.localeCompare(b.name))
            .map(({ id, name }) => <option key={id} value={id}>{name}</option>)}
        </optgroup>
      ))}
    </select>
  )
}
