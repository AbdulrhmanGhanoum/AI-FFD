from pathlib import Path
from datetime import date
import sys
import time

import requests
import psycopg2
from psycopg2.extras import execute_values


# =====================================================
# CONFIGURATION
# =====================================================

DB = "host=localhost port=5433 dbname=aiffd_restore user=postgres password=aiffd"

API_URL = "https://archive-api.open-meteo.com/v1/archive"

SOURCE = "era5_daily"

BATCH_SIZE = 40

DAILY_VARIABLES = [
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant",
    "precipitation_sum",
    "surface_pressure_mean"
]

# Reuse the same 120 weather coordinates as ingest/weather.py.
POINTS = [
    (
        round(40.3 + i * 0.1, 1),
        round(29.9 + j * 0.1, 1)
    )
    for i in range(10)
    for j in range(12)
]


# =====================================================
# DATABASE TABLE
# =====================================================

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS public.weather_daily (
    source TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    weather_date DATE NOT NULL,

    temp_max_c REAL,
    humidity_mean_pct REAL,
    wind_speed_max_ms REAL,
    wind_direction_dominant_deg REAL,
    precipitation_sum_mm REAL,
    surface_pressure_mean_hpa REAL,

    PRIMARY KEY (source, lat, lon, weather_date)
);
"""

INSERT_SQL = """
INSERT INTO public.weather_daily (
    source,
    lat,
    lon,
    weather_date,
    temp_max_c,
    humidity_mean_pct,
    wind_speed_max_ms,
    wind_direction_dominant_deg,
    precipitation_sum_mm,
    surface_pressure_mean_hpa
)
VALUES %s

ON CONFLICT (source, lat, lon, weather_date)
DO UPDATE SET
    temp_max_c = EXCLUDED.temp_max_c,
    humidity_mean_pct = EXCLUDED.humidity_mean_pct,
    wind_speed_max_ms = EXCLUDED.wind_speed_max_ms,
    wind_direction_dominant_deg =
        EXCLUDED.wind_direction_dominant_deg,
    precipitation_sum_mm = EXCLUDED.precipitation_sum_mm,
    surface_pressure_mean_hpa =
        EXCLUDED.surface_pressure_mean_hpa;
"""


# =====================================================
# HELPERS
# =====================================================

def as_float(value):
    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fetch_weather(session, params):

    for attempt in range(4):

        try:
            response = session.get(
                API_URL,
                params=params,
                timeout=180
            )

            if response.status_code == 429:
                raise RuntimeError(
                    "Open-Meteo rate limit reached. "
                    "Stop this run and retry the remaining years "
                    "after the daily quota resets."
                )

            response.raise_for_status()

            payload = response.json()

            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(
                    payload.get("reason", "Open-Meteo API error")
                )

            return payload

        except requests.RequestException:

            if attempt == 3:
                raise

            delay = 10 * (attempt + 1)

            print(
                f"Temporary API error. Retrying in {delay} seconds..."
            )

            time.sleep(delay)


# =====================================================
# MAIN DOWNLOAD
# =====================================================

def download_year(connection, session, year):

    start_date = f"{year}-01-01"
    end_date = f"{year}-12-31"

    print("\n========================================")
    print("DOWNLOADING HISTORICAL WEATHER:", year)
    print("========================================")

    year_rows = 0

    for offset in range(0, len(POINTS), BATCH_SIZE):

        batch = POINTS[offset:offset + BATCH_SIZE]

        latitudes = ",".join(str(p[0]) for p in batch)
        longitudes = ",".join(str(p[1]) for p in batch)

        params = {
            "latitude": latitudes,
            "longitude": longitudes,
            "start_date": start_date,
            "end_date": end_date,
            "daily": ",".join(DAILY_VARIABLES),
            "models": "era5",
            "timezone": "UTC",
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm"
        }

        print(
            f"Requesting {year}: "
            f"locations {offset + 1}-{offset + len(batch)} "
            f"of {len(POINTS)}"
        )

        payload = fetch_weather(session, params)

        if isinstance(payload, dict):
            if len(batch) != 1:
                raise RuntimeError(
                    "Expected a list of responses for multiple locations."
                )
            locations = [payload]
        else:
            locations = payload

        if len(locations) != len(batch):
            raise RuntimeError(
                f"Expected {len(batch)} location responses, "
                f"received {len(locations)}."
            )

        rows = []

        for (lat, lon), location in zip(batch, locations):

            daily = location.get("daily")

            if not daily:
                raise RuntimeError(
                    f"No daily weather data for {lat}, {lon}"
                )

            required_fields = ["time"] + DAILY_VARIABLES

            missing = [
                field for field in required_fields
                if field not in daily
            ]

            if missing:
                raise RuntimeError(
                    f"Missing API fields for {lat}, {lon}: {missing}"
                )

            dates = daily["time"]

            arrays = [
                daily[field]
                for field in DAILY_VARIABLES
            ]

            if any(len(values) != len(dates) for values in arrays):
                raise RuntimeError(
                    f"Inconsistent daily array lengths at {lat}, {lon}"
                )

            for i, date_string in enumerate(dates):

                weather_date = date.fromisoformat(date_string)

                rows.append((
                    SOURCE,
                    lat,
                    lon,
                    weather_date,
                    as_float(daily["temperature_2m_max"][i]),
                    as_float(daily["relative_humidity_2m_mean"][i]),
                    as_float(daily["wind_speed_10m_max"][i]),
                    as_float(daily["wind_direction_10m_dominant"][i]),
                    as_float(daily["precipitation_sum"][i]),
                    as_float(daily["surface_pressure_mean"][i])
                ))

        with connection.cursor() as cursor:

            execute_values(
                cursor,
                INSERT_SQL,
                rows,
                page_size=2000
            )

        connection.commit()

        year_rows += len(rows)

        print(
            "Saved:",
            f"{len(rows):,}",
            "daily weather records"
        )

        time.sleep(1)

    expected = (
        date(year, 12, 31) - date(year, 1, 1)
    ).days + 1

    expected *= len(POINTS)

    print("\nYear:", year)
    print("Expected records:", f"{expected:,}")
    print("Downloaded records:", f"{year_rows:,}")

    if year_rows != expected:
        raise RuntimeError(
            f"Year {year} record count does not match expectation."
        )


# =====================================================
# REPORT
# =====================================================

def report(connection):

    with connection.cursor() as cursor:

        cursor.execute("""
            SELECT
                source,
                COUNT(*) AS records,
                COUNT(DISTINCT weather_date) AS days,
                COUNT(DISTINCT (lat, lon)) AS locations,
                MIN(weather_date),
                MAX(weather_date),

                COUNT(*) FILTER (
                    WHERE temp_max_c IS NULL
                       OR humidity_mean_pct IS NULL
                       OR wind_speed_max_ms IS NULL
                       OR precipitation_sum_mm IS NULL
                ) AS rows_with_missing_core_features

            FROM public.weather_daily
            GROUP BY source;
        """)

        print("\n========== WEATHER DATABASE SUMMARY ==========")

        for row in cursor.fetchall():
            print("Source:", row[0])
            print("Records:", f"{row[1]:,}")
            print("Days:", row[2])
            print("Locations:", row[3])
            print("First date:", row[4])
            print("Last date:", row[5])
            print("Rows with missing core features:", row[6])


# =====================================================
# ENTRY POINT
# =====================================================

def main():

    start_year = int(sys.argv[1]) if len(sys.argv) > 1 else 2021
    end_year = int(sys.argv[2]) if len(sys.argv) > 2 else 2025

    if start_year > end_year:
        raise ValueError("Start year cannot exceed end year.")

    if start_year < 1950 or end_year > date.today().year:
        raise ValueError("Requested years are outside ERA5 availability.")

    print("AI-FFD HISTORICAL WEATHER INGESTION")
    print("Model: ERA5")
    print("Source:", SOURCE)
    print("Locations:", len(POINTS))
    print("Years:", start_year, "-", end_year)

    with requests.Session() as session:
        with psycopg2.connect(DB) as connection:

            with connection.cursor() as cursor:

                cursor.execute(CREATE_TABLE_SQL)

                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS
                    weather_daily_date_idx
                    ON public.weather_daily(weather_date);
                """)

            connection.commit()

            for year in range(start_year, end_year + 1):
                download_year(connection, session, year)

            report(connection)

    print("\nHISTORICAL WEATHER IMPORT COMPLETE")


if __name__ == "__main__":
    main()
