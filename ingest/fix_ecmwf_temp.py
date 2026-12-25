"""Fill ECMWF daily max temperature from hourly values, then compare with ERA5."""
import psycopg2
import requests
from psycopg2.extras import execute_values

from compare_ecmwf import DB, POINTS, URL


def main():
    rows = []
    for k in range(0, len(POINTS), 40):
        batch = POINTS[k:k + 40]
        response = requests.get(URL, timeout=180, params={
            "latitude": ",".join(str(p[0]) for p in batch),
            "longitude": ",".join(str(p[1]) for p in batch),
            "start_date": "2025-06-01", "end_date": "2025-08-31",
            "hourly": "temperature_2m", "models": "ecmwf_ifs", "timezone": "UTC"})
        if not response.ok:
            raise SystemExit(f"API error {response.status_code}: {response.text}")
        for (lat, lon), location in zip(batch, response.json()):
            days = {}
            hourly = location["hourly"]
            for time, temp in zip(hourly["time"], hourly["temperature_2m"]):
                if temp is not None:
                    days.setdefault(time[:10], []).append(temp)
            # Only complete days, so a gap cannot lower the maximum
            rows += [(lat, lon, day, max(v)) for day, v in days.items() if len(v) == 24]

    if not rows:
        raise SystemExit("No complete days of hourly temperature returned.")

    with psycopg2.connect(DB) as con, con.cursor() as cur:
        execute_values(cur, """
            UPDATE weather_daily w SET temp_max_c = v.temp
            FROM (VALUES %s) AS v(lat, lon, day, temp)
            WHERE w.source = 'ecmwf_ifs_daily' AND w.lat = v.lat::real
              AND w.lon = v.lon::real AND w.weather_date = v.day::date
        """, rows, page_size=2000)

        cur.execute("""
            SELECT count(*), avg(e.temp_max_c), avg(i.temp_max_c),
                   avg(i.temp_max_c - e.temp_max_c),
                   avg(abs(i.temp_max_c - e.temp_max_c)), corr(i.temp_max_c, e.temp_max_c)
            FROM weather_daily e
            JOIN weather_daily i USING (lat, lon, weather_date)
            WHERE e.source = 'era5_daily' AND i.source = 'ecmwf_ifs_daily'
              AND i.temp_max_c IS NOT NULL AND e.temp_max_c IS NOT NULL
        """)
        n, *stats = cur.fetchone()
        print("pairs | ERA5 mean | ECMWF mean | ECMWF-ERA5 | mean abs diff | correlation")
        print(n, *("n/a" if s is None else f"{s:.2f}" for s in stats), sep=" | ")


if __name__ == "__main__":
    main()
