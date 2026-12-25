"""Build the daily cell-level training table: features up to day t, label = fire on day t+1."""
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "training_era5.parquet"
DB = "host=localhost port=5433 dbname=aiffd_restore user=postgres password=aiffd"


def query(cur, sql):
    cur.execute(sql)
    return pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])


def main():
    with psycopg2.connect(DB) as con, con.cursor() as cur:
        cells = query(cur, """
            SELECT cell_id, forest_frac, ST_Y(ST_Centroid(geom)) AS lat,
                   ST_X(ST_Centroid(geom)) AS lon
            FROM grid_cell
            WHERE forest_frac > 0 AND cell_id IN (SELECT cell_id FROM sakarya_grid_cell)
            ORDER BY cell_id""")
        weather = query(cur, """
            SELECT lat, lon, weather_date AS day, temp_max_c AS temp,
                   humidity_mean_pct AS humidity, wind_speed_max_ms AS wind,
                   wind_direction_dominant_deg AS wind_dir,
                   precipitation_sum_mm AS rain, surface_pressure_mean_hpa AS pressure
            FROM weather_daily WHERE source = 'era5_daily'""")
        fires = query(cur, """
            SELECT DISTINCT cell_id, acq_date AS day FROM fire_detection_all
            WHERE worldcover_class = 10 AND confidence IN ('n','h') AND type = 0
              AND satellite IN ('SNPP','N20')""")

    weather["day"] = pd.to_datetime(weather["day"])
    fires["day"] = pd.to_datetime(fires["day"])
    wide = weather.pivot(index="day", columns=["lat", "lon"]).sort_index()
    days = wide.index
    points = np.array(wide["temp"].columns.tolist(), dtype=float)

    # Weather features, one (days x points) array each
    f = {name: wide[name] for name in ["temp", "humidity", "wind", "rain", "pressure"]}
    f["wind_sin"] = np.sin(np.radians(wide["wind_dir"]))
    f["wind_cos"] = np.cos(np.radians(wide["wind_dir"]))
    for n in (7, 30):
        f[f"rain_{n}d"] = wide["rain"].rolling(n).sum()
        f[f"temp_{n}d"] = wide["temp"].rolling(n).mean()
        f[f"humidity_{n}d"] = wide["humidity"].rolling(n).mean()
    f = {k: v.to_numpy(dtype="float32") for k, v in f.items()}

    # Nearest weather point for each cell
    scale = np.cos(np.radians(40.7))
    dist = ((cells["lat"].to_numpy()[:, None] - points[:, 0]) ** 2
            + ((cells["lon"].to_numpy()[:, None] - points[:, 1]) * scale) ** 2)
    nearest = dist.argmin(axis=1)

    # Fire matrix (days x cells)
    fire = np.zeros((len(days), len(cells)), dtype="int8")
    d = days.get_indexer(fires["day"])
    c = pd.Index(cells["cell_id"]).get_indexer(fires["cell_id"])
    ok = (d >= 0) & (c >= 0)
    fire[d[ok], c[ok]] = 1
    past30 = pd.DataFrame(fire).rolling(30, min_periods=1).sum().to_numpy("float32")

    # Day t needs 30 days of history and a following day for the label
    t = np.arange(29, len(days) - 1)
    n_cells = len(cells)
    table = pd.DataFrame({
        "day": np.repeat(days[t], n_cells),
        "cell_id": np.tile(cells["cell_id"].to_numpy("int32"), len(t)),
    })
    for name, values in f.items():
        table[name] = values[np.ix_(t, nearest)].ravel()
    for name in ["forest_frac", "lat", "lon"]:
        table[name] = np.tile(cells[name].to_numpy("float32"), len(t))
    angle = 2 * np.pi * (days[t + 1].dayofyear.to_numpy() / 365.25)
    table["season_sin"] = np.repeat(np.sin(angle).astype("float32"), n_cells)
    table["season_cos"] = np.repeat(np.cos(angle).astype("float32"), n_cells)
    table["fires_past_30d"] = past30[t].ravel()
    table["fire_next_day"] = fire[t + 1].ravel()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT, index=False)

    print(f"Rows: {len(table):,}  Columns: {table.shape[1]}")
    print(f"Missing values: {int(table.isna().sum().sum())}")
    print(f"Fire cell-days in database: {len(fires)}, in forest cells: {int(fire.sum())}")
    print("\nPositives by year of the predicted day:")
    year = (table["day"] + pd.Timedelta(days=1)).dt.year
    print(table.groupby(year)["fire_next_day"].sum().to_string())
    print("\nSaved:", OUT)


if __name__ == "__main__":
    main()
