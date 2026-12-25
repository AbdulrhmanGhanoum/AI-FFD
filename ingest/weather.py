"""python ingest/weather.py era5      (every 5 days: model update data)
python ingest/weather.py forecast  (live prediction input)"""
import sys
from datetime import date, timedelta
import psycopg2, requests
from psycopg2.extras import execute_values

DB = "host=localhost port=5433 dbname=aiffd_restore user=postgres password=aiffd"
VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "wind_direction_10m", "precipitation", "surface_pressure"]
# about 10 km spacing over the Sakarya box
POINTS = [(round(40.3 + i * 0.1, 1), round(29.9 + j * 0.1, 1)) for i in range(10) for j in range(12)]

mode = sys.argv[1]
params = {"hourly": ",".join(VARS), "wind_speed_unit": "ms", "timezone": "UTC"}
if mode == "era5":
    url = "https://archive-api.open-meteo.com/v1/archive"
    end = date.today() - timedelta(days=6)  # ERA5-Land lags about 5 days
    params |= {"models": "era5_land", "start_date": end - timedelta(days=4), "end_date": end}
elif mode == "forecast":
    url = "https://api.open-meteo.com/v1/forecast"
    params |= {"models": "ecmwf_ifs", "past_days": 7, "forecast_days": 2}
else:
    sys.exit(__doc__)

with psycopg2.connect(DB) as con, con.cursor() as cur:
    for k in range(0, len(POINTS), 40):
        batch = POINTS[k:k + 40]
        params["latitude"] = ",".join(str(p[0]) for p in batch)
        params["longitude"] = ",".join(str(p[1]) for p in batch)
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        rows = []
        for (lat, lon), loc in zip(batch, r.json()):
            h = loc["hourly"]
            rows += [(mode, lat, lon, *v) for v in zip(h["time"], *(h[n] for n in VARS))]
        execute_values(cur, """INSERT INTO weather_hourly VALUES %s
            ON CONFLICT (source,lat,lon,time) DO UPDATE SET temp_c=excluded.temp_c,
            humidity=excluded.humidity, wind_speed=excluded.wind_speed, wind_dir=excluded.wind_dir,
            precip_mm=excluded.precip_mm, pressure_hpa=excluded.pressure_hpa""", rows)
        print(f"saved {len(rows)} rows")
