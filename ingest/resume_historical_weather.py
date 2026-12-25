from datetime import date
import sys
import time

import requests
import psycopg2
from psycopg2.extras import execute_values


DB = "host=localhost port=5433 dbname=aiffd_restore user=postgres password=aiffd"

API_URL = "https://archive-api.open-meteo.com/v1/archive"

SOURCE = "era5_daily"

BATCH_SIZE = 20

VARIABLES = [
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant",
    "precipitation_sum",
    "surface_pressure_mean"
]

POINTS = [
    (
        round(40.3 + i * 0.1, 1),
        round(29.9 + j * 0.1, 1)
    )
    for i in range(10)
    for j in range(12)
]

INSERT_SQL = """
INSERT INTO public.weather_daily (
    source, lat, lon, weather_date,
    temp_max_c, humidity_mean_pct,
    wind_speed_max_ms, wind_direction_dominant_deg,
    precipitation_sum_mm, surface_pressure_mean_hpa
)
VALUES %s
ON CONFLICT (source, lat, lon, weather_date)
DO UPDATE SET
    temp_max_c = EXCLUDED.temp_max_c,
    humidity_mean_pct = EXCLUDED.humidity_mean_pct,
    wind_speed_max_ms = EXCLUDED.wind_speed_max_ms,
    wind_direction_dominant_deg = EXCLUDED.wind_direction_dominant_deg,
    precipitation_sum_mm = EXCLUDED.precipitation_sum_mm,
    surface_pressure_mean_hpa = EXCLUDED.surface_pressure_mean_hpa;
"""


def expected_days(year):
    return (date(year + 1, 1, 1) - date(year, 1, 1)).days


def get_completed_locations(connection, year):
    start = date(year, 1, 1)
    end = date(year, 12, 31)
    expected = expected_days(year)

    with connection.cursor() as cur:
        cur.execute("""
            SELECT lat, lon, COUNT(*)
            FROM public.weather_daily
            WHERE source = %s
              AND weather_date BETWEEN %s AND %s
            GROUP BY lat, lon
        """, (SOURCE, start, end))

        return {
            (round(float(lat), 1), round(float(lon), 1))
            for lat, lon, count in cur.fetchall()
            if count == expected
        }


def fetch_with_retry(session, params):
    for attempt in range(6):
        try:
            response = session.get(
                API_URL,
                params=params,
                timeout=180
            )

            if response.status_code == 429:
                body = response.text[:1500]
                print("\nHTTP 429 response:")
                print(body or "(empty response body)")

                lower = body.lower()

                if (
                    "daily" in lower and "limit" in lower
                ) or (
                    "quota exceeded" in lower
                ):
                    raise RuntimeError(
                        "The API reports a quota limit. "
                        "Stop and retry after the quota resets."
                    )

                retry_header = response.headers.get("Retry-After")

                try:
                    wait = int(retry_header)
                except (TypeError, ValueError):
                    wait = min(180, 15 * (2 ** attempt))

                if attempt == 5:
                    break

                print(f"Retrying after {wait} seconds...")
                time.sleep(wait)
                continue

            if response.status_code in (500, 502, 503, 504):
                if attempt == 5:
                    response.raise_for_status()

                wait = min(120, 10 * (2 ** attempt))
                print(
                    f"Temporary server error "
                    f"{response.status_code}. Waiting {wait}s."
                )
                time.sleep(wait)
                continue

            if not response.ok:
                raise RuntimeError(
                    f"HTTP {response.status_code}: "
                    f"{response.text[:1500]}"
                )

            payload = response.json()

            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(
                    payload.get("reason", "Open-Meteo API error")
                )

            return payload

        except requests.RequestException as exc:
            if attempt == 5:
                raise

            wait = min(120, 10 * (2 ** attempt))
            print(f"Network error: {exc}")
            print(f"Retrying after {wait} seconds...")
            time.sleep(wait)

    raise RuntimeError(
        "Request failed after multiple retries."
    )


def download_batch(connection, session, year, batch):

    params = {
        "latitude": ",".join(str(p[0]) for p in batch),
        "longitude": ",".join(str(p[1]) for p in batch),
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "daily": ",".join(VARIABLES),
        "models": "era5",
        "timezone": "UTC",
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm"
    }

    payload = fetch_with_retry(session, params)

    locations = payload if isinstance(payload, list) else [payload]

    if len(locations) != len(batch):
        raise RuntimeError(
            f"Expected {len(batch)} responses, got {len(locations)}."
        )

    rows = []
    expected = expected_days(year)

    for (lat, lon), location in zip(batch, locations):

        daily = location.get("daily")

        if not daily:
            raise RuntimeError(
                f"No daily data returned for {lat}, {lon}."
            )

        for variable in VARIABLES:
            if variable not in daily:
                raise RuntimeError(
                    f"Missing API variable: {variable}"
                )

        dates = daily["time"]

        if len(dates) != expected:
            raise RuntimeError(
                f"Incomplete year for location {lat}, {lon}: "
                f"received {len(dates)}, expected {expected} days."
            )

        for i, day in enumerate(dates):
            rows.append((
                SOURCE,
                lat,
                lon,
                date.fromisoformat(day),
                daily["temperature_2m_max"][i],
                daily["relative_humidity_2m_mean"][i],
                daily["wind_speed_10m_max"][i],
                daily["wind_direction_10m_dominant"][i],
                daily["precipitation_sum"][i],
                daily["surface_pressure_mean"][i]
            ))

    with connection.cursor() as cur:
        execute_values(
            cur,
            INSERT_SQL,
            rows,
            page_size=2000
        )

    connection.commit()

    return len(rows)


def download_year(connection, session, year):

    print("\n========================================")
    print("YEAR:", year)
    print("========================================")

    completed = get_completed_locations(connection, year)

    print(
        "Already completed locations:",
        f"{len(completed)}/{len(POINTS)}"
    )

    remaining = [
        point for point in POINTS
        if point not in completed
    ]

    if not remaining:
        print("Year already complete. Skipping.")
        return

    total_saved = 0

    for offset in range(0, len(remaining), BATCH_SIZE):

        batch = remaining[offset:offset + BATCH_SIZE]

        print(
            f"\nRequesting {len(batch)} locations. "
            f"Remaining after this batch: "
            f"{len(remaining) - offset - len(batch)}"
        )

        count = download_batch(
            connection, session, year, batch
        )

        total_saved += count

        print("Saved:", f"{count:,}", "records")
        time.sleep(3)

    completed = get_completed_locations(connection, year)

    print("\nYear completed:", year)
    print("Locations complete:", len(completed), "/", len(POINTS))
    print("New records saved:", f"{total_saved:,}")


def main():

    start_year = int(sys.argv[1]) if len(sys.argv) > 1 else 2021
    end_year = int(sys.argv[2]) if len(sys.argv) > 2 else 2023

    if start_year > end_year:
        raise ValueError("Invalid year range.")

    if start_year < 1950 or end_year > date.today().year:
        raise ValueError("Invalid historical date range.")

    print("AI-FFD RESUMABLE WEATHER DOWNLOADER")
    print("Model: ERA5")
    print("Locations:", len(POINTS))
    print("Batch size:", BATCH_SIZE)
    print("Years:", start_year, "-", end_year)

    with requests.Session() as session:
        with psycopg2.connect(DB) as connection:

            with connection.cursor() as cur:
                cur.execute("""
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
                        PRIMARY KEY (
                            source, lat, lon, weather_date
                        )
                    )
                """)

            connection.commit()

            for year in range(start_year, end_year + 1):
                download_year(connection, session, year)

            with connection.cursor() as cur:
                cur.execute("""
                    SELECT
                        COUNT(*),
                        COUNT(DISTINCT (lat, lon)),
                        COUNT(DISTINCT weather_date),
                        MIN(weather_date),
                        MAX(weather_date)
                    FROM public.weather_daily
                    WHERE source = %s
                      AND weather_date BETWEEN %s AND %s
                """, (
                    SOURCE,
                    date(start_year, 1, 1),
                    date(end_year, 12, 31)
                ))

                result = cur.fetchone()

                print("\n========== DATABASE SUMMARY ==========")
                print("Records:", f"{result[0]:,}")
                print("Locations:", result[1])
                print("Days:", result[2])
                print("First date:", result[3])
                print("Last date:", result[4])

    print("\nWEATHER DOWNLOAD FINISHED")


if __name__ == "__main__":
    main()
