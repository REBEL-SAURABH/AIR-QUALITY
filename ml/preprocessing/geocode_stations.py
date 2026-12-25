
import pandas as pd
import time
from geopy.geocoders import Nominatim

INPUT = "dataset/raw/stations_info.csv"
OUTPUT = "dataset/processed/stations_coordinates.csv"

df = pd.read_csv(INPUT)

geolocator = Nominatim(
    user_agent="AirGuard_Air_Quality_Project"
)

city_cache = {}

for index, row in df.iterrows():
    city = str(row["city"]).strip()
    state = str(row["state"]).strip()

    key = (city, state)

    if key not in city_cache:
        query = f"{city}, {state}, India"

        try:
            location = geolocator.geocode(
                query,
                timeout=15
            )

            if location:
                city_cache[key] = (
                    location.latitude,
                    location.longitude
                )
                print(f"Found: {city}, {state}")
            else:
                city_cache[key] = (None, None)
                print(f"Not found: {city}, {state}")

        except Exception as error:
            city_cache[key] = (None, None)
            print(f"Error: {city} - {error}")

        time.sleep(1.1)

    lat, lon = city_cache[key]

    df.loc[index, "latitude"] = lat
    df.loc[index, "longitude"] = lon

df.to_csv(OUTPUT, index=False)

print("\nGeocoding completed!")
print("Total stations:", len(df))
print("Coordinates found:", df["latitude"].notna().sum())
print("Coordinates missing:", df["latitude"].isna().sum())
print("Saved:", OUTPUT)
