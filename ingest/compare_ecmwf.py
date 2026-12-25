"""Download ECMWF IFS daily weather for summer 2025 and compare it with ERA5."""
import psycopg2
import requests
from psycopg2.extras import execute_values

DB = "host=localhost port=5433 dbname=aiffd_restore user=postgres password=aiffd"
URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
# Same variables, in the same order as the weather_daily columns
VARS = ["temperature_2m_max", "relative_humidity_2m_mean", "wind_speed_10m_max",
        "wind_direction_10m_dominant", "precipitation_sum", "surface_pressure_mean"]
COLS = ["temp_max_c", "humidity_mean_pct", "wind_speed_max_ms", "precipitation_sum_mm",
        "surface_pressure_mean_hpa"]
POINTS = [(round(40.3 + i * 0.1, 1), round(29.9 + j * 0.1, 1))
          for i in range(10) for j in range(12)]


def main():
    rows = []
    for k in range(0, len(POINTS), 40):
        batch = POINTS[k:k + 40]
        response = requests.get(URL, timeout=180, params={
            "latitude": ",".join(str(p[0]) for p in batch),
            "longitude": ",".join(str(p[1]) for p in batch),
            "start_date": "2025-06-01", "end_date": "2025-08-31",
            "daily": ",".join(VARS), "models": "ecmwf_ifs",
            "timezone": "UTC", "wind_speed_unit": "ms"})
        if not response.ok:
            raise SystemExit(f"API error {response.status_code}: {response.text}")
        for (lat, lon), location in zip(batch, response.json()):
            daily = location["daily"]
            rows += [("ecmwf_ifs_daily", lat, lon, *values)
                     for values in zip(daily["time"], *(daily[v] for v in VARS))]

    with psycopg2.connect(DB) as con, con.cursor() as cur:
        execute_values(cur, """
            INSERT INTO weather_daily (source, lat, lon, weather_date, temp_max_c,
                humidity_mean_pct, wind_speed_max_ms, wind_direction_dominant_deg,
                precipitation_sum_mm, surface_pressure_mean_hpa)
            VALUES %s ON CONFLICT DO NOTHING""", rows, page_size=2000)

        print(f"Downloaded {len(rows):,} rows\n")
        print("variable | pairs | ERA5 mean | ECMWF mean | ECMWF-ERA5 | mean abs diff | correlation")
        for col in COLS:
            cur.execute(f"""
                SELECT count(i.{col} - e.{col}),
                       avg(e.{col}), avg(i.{col}), avg(i.{col} - e.{col}),
                       avg(abs(i.{col} - e.{col})), corr(i.{col}, e.{col})
                FROM weather_daily e
                JOIN weather_daily i USING (lat, lon, weather_date)
                WHERE e.source = 'era5_daily' AND i.source = 'ecmwf_ifs_daily'""")
            n, *stats = cur.fetchone()
            text = " | ".join("n/a" if s is None else f"{s:.2f}" for s in stats)
            print(f"{col} | {n} | {text}")


if __name__ == "__main__":
    main()
