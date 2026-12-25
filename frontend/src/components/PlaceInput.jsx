import { useEffect, useId, useState } from 'react'
import { searchPlaces } from '../places'

const MIN_LETTERS = 3
const TYPING_PAUSE_MS = 350

// Text box with place suggestions. `place` is { label, position };
// position is null until a suggestion is chosen.
export default function PlaceInput({ place, onChange, placeholder }) {
  const [suggestions, setSuggestions] = useState([])
  const [message, setMessage] = useState('')
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(-1)
  const listId = useId()

  const { label, position } = place
  const canSearch = !position && label.trim().length >= MIN_LETTERS

  useEffect(() => {
    if (!canSearch) return

    // Wait for a pause in typing, and drop answers to older text
    const controller = new AbortController()
    const timer = setTimeout(() => {
      searchPlaces(label, controller.signal)
        .then(results => {
          setSuggestions(results)
          setMessage(results.length ? '' : 'No places found')
          setActive(-1)
        })
        .catch(error => {
          if (error.name === 'AbortError') return
          setSuggestions([])
          setMessage('Suggestions are not available right now')
        })
    }, TYPING_PAUSE_MS)

    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [label, canSearch])

  const choose = suggestion => {
    onChange(suggestion)
    setSuggestions([])
    setMessage('')
    setOpen(false)
    setActive(-1)
  }

  const handleKeyDown = event => {
    if (!open || !suggestions.length) return
    const count = suggestions.length

    if (event.key === 'ArrowDown') {
      event.preventDefault()
      setActive(index => (index + 1) % count)
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      setActive(index => (index <= 0 ? count - 1 : index - 1))
    } else if (event.key === 'Enter' && active >= 0) {
      event.preventDefault()
      choose(suggestions[active])
    } else if (event.key === 'Escape') {
      setOpen(false)
    }
  }

  const showList = open && canSearch && (suggestions.length > 0 || message)

  return (
    <div className="place-input">
      <input
        value={label}
        onChange={event => {
          onChange({ label: event.target.value, position: null })
          setOpen(true)
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onKeyDown={handleKeyDown}
        placeholder={placeholder}
        aria-label={placeholder}
        role="combobox"
        aria-autocomplete="list"
        aria-expanded={Boolean(showList)}
        aria-controls={listId}
        aria-activedescendant={active >= 0 ? `${listId}-${active}` : undefined}
        autoComplete="off"
        required
      />

      {showList && (
        <ul className="place-suggestions" id={listId} role="listbox">
          {suggestions.map((suggestion, index) => (
            <li
              key={suggestion.label}
              id={`${listId}-${index}`}
              role="option"
              aria-selected={index === active}
              // Keeps the focus in the text box until the click is handled
              onMouseDown={event => event.preventDefault()}
              onClick={() => choose(suggestion)}
            >
              {suggestion.label}
            </li>
          ))}
          {message && <li className="place-message">{message}</li>}
        </ul>
      )}
    </div>
  )
}
