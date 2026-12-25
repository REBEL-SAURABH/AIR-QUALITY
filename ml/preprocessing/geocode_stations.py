"""Add city coordinates to the station list, from OpenStreetMap (Nominatim).

Run only when the station list changes. Usage policy of the service:
https://operations.osmfoundation.org/policies/nominatim/
(one request per second, no regular bulk use, results are saved here).
"""

import time

import pandas as pd
from geopy.exc import GeocoderServiceError
from geopy.geocoders import Nominatim

INPUT = "dataset/raw/stations_info.csv"
OUTPUT = "dataset/processed/stations_coordinates.csv"

# Places the search below does not find by their name in the station list.
# Checked by hand against OpenStreetMap. None: no reliable position found.
CHECKED_BY_HAND = {
    "Bileipada": None,
    "Brajrajnagar": (21.826, 83.919),
    "Byrnihat": (26.054, 91.870),
    "Chamarajanagar": (11.924, 76.939),
    "Chhal": (22.097, 83.112),
    "Chikkaballapur": (13.436, 77.731),
    "Gadag": (15.422, 75.638),
    "Kunjemura": None,
    "Manguraha": None,  # the only match is a different place, over 100 km away
    "Milupara": None,
    "Nandesari": (22.418, 73.095),
    "Palkalaiperur": (10.675, 78.742),
    "Suakati": None,
    "Tensa": (21.870, 85.168),
    "Tirupur": (11.102, 77.345),
    "Tumidih": None,
    "Yadgir": (16.775, 77.127),
    "Yamuna Nagar": (30.123, 77.286),
}


def choose(results):
    """Prefer the city itself. The centre of a district with the same name
    can be tens of kilometres away from it."""
    for result in results:
        if result["addresstype"] in ("city", "town"):
            return float(result["lat"]), float(result["lon"])
    if results:
        return float(results[0]["lat"]), float(results[0]["lon"])
    return None


def find_city(geolocator, city, state):
    if city in CHECKED_BY_HAND:
        return CHECKED_BY_HAND[city]

    time.sleep(1.1)
    found = geolocator.geocode(
        {"city": city, "state": state, "country": "India"},
        exactly_one=False, limit=5, timeout=15,
    )
    return choose([place.raw for place in found or []])


def add_coordinates(stations, find):
    positions = {}
    for city, state in stations[["city", "state"]].drop_duplicates().to_numpy():
        positions[city, state] = find(city.strip(), state.strip())
        if positions[city, state] is None:
            print(f"No position: {city}, {state}")

    pairs = [positions[key] or (None, None)
             for key in zip(stations["city"], stations["state"])]
    return stations.assign(
        latitude=[lat for lat, _ in pairs], longitude=[lon for _, lon in pairs]
    )


def main():
    # Nominatim() returns raw results that include "addresstype"
    geolocator = Nominatim(user_agent="air-quality-student-project")
    try:
        result = add_coordinates(
            pd.read_csv(INPUT),
            lambda city, state: find_city(geolocator, city, state),
        )
    except GeocoderServiceError as error:
        raise SystemExit(f"Stopped, nothing saved: {error}")

    result.to_csv(OUTPUT, index=False)
    print("Stations:", len(result), "without position:", result["latitude"].isna().sum())


if __name__ == "__main__":
    main()
