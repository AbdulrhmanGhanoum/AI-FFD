"""Score tomorrow's risk from live ECMWF weather and recent FIRMS detections."""
import csv
import io
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
import rasterio
import requests
from psycopg2.extras import execute_values
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DB = "host=localhost port=5433 dbname=aiffd_restore user=postgres password=aiffd"
DATA = ROOT / "data" / "processed" / "training_era5.parquet"
FINAL = ROOT / "models" / "xgb_2026.json"
POINTS = [(round(40.3 + i * 0.1, 1), round(29.9 + j * 0.1, 1))
          for i in range(10) for j in range(12)]
DAILY = {"relative_humidity_2m_mean": "humidity", "wind_speed_10m_max": "wind",
         "wind_direction_10m_dominant": "wind_dir", "precipitation_sum": "rain",
         "surface_pressure_mean": "pressure"}


def final_model():
    """Train once on all 2021-2025 data, then reuse the saved file."""
    model = XGBClassifier()
    if not FINAL.exists():
        print("Training the final model on 2021-2025...")
        table = pd.read_parquet(DATA)
        x = table.drop(columns=["day", "cell_id", "fire_next_day"])
        y = table["fire_next_day"]
        model = XGBClassifier(
            tree_method="hist", device="cuda", n_estimators=300, max_depth=4,
            learning_rate=0.03, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=5, scale_pos_weight=math.sqrt((len(y) - y.sum()) / y.sum()),
            random_state=42)
        model.fit(x, y)
        model.save_model(FINAL)
    model.load_model(FINAL)
    model.set_params(device="cpu")
    return model


def live_weather(today):
    """One row per point: weather for today (t), with 7 and 30-day statistics."""
    frames = []
    for k in range(0, len(POINTS), 40):
        batch = POINTS[k:k + 40]
        r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=180, params={
            "latitude": ",".join(str(p[0]) for p in batch),
            "longitude": ",".join(str(p[1]) for p in batch),
            "hourly": "temperature_2m", "daily": ",".join(DAILY),
            "models": "ecmwf_ifs", "past_days": 35, "forecast_days": 1,
            "timezone": "UTC", "wind_speed_unit": "ms"})
        if not r.ok:
            raise SystemExit(f"Weather API error {r.status_code}: {r.text}")
        for (lat, lon), loc in zip(batch, r.json()):
            hourly = pd.Series(loc["hourly"]["temperature_2m"],
                               index=pd.to_datetime(loc["hourly"]["time"]), dtype="float64")
            d = pd.DataFrame({new: loc["daily"][old] for old, new in DAILY.items()},
                             index=pd.to_datetime(loc["daily"]["time"]), dtype="float64")
            d["temp"] = hourly.resample("D").max()
            d = d.loc[:today].tail(30)
            if len(d) < 30 or d.isna().any().any():
                raise SystemExit(f"Incomplete weather for {lat}, {lon}")

            # Adjust ECMWF towards ERA5 (differences measured on summer 2025)
            d["temp"] += 1.55
            d["humidity"] = (d["humidity"] - 1.39).clip(0, 100)
            d["wind"] = (d["wind"] - 0.34).clip(lower=0)
            d["rain"] *= 0.34 / 0.47
            d["pressure"] -= 0.14

            row = d.iloc[-1].to_dict()
            row["wind_sin"] = math.sin(math.radians(row["wind_dir"]))
            row["wind_cos"] = math.cos(math.radians(row["wind_dir"]))
            for n in (7, 30):
                row[f"rain_{n}d"] = d["rain"].tail(n).sum()
                row[f"temp_{n}d"] = d["temp"].tail(n).mean()
                row[f"humidity_{n}d"] = d["humidity"].tail(n).mean()
            frames.append(row)
    return pd.DataFrame(frames)


def recent_fires(cur, today, key):
    """Forest fire days per cell in the 30 days up to today."""
    cur.execute("SELECT ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom) "
                "FROM sakarya_boundary WHERE boundary_id = 1")
    area = ",".join(f"{v:.3f}" for v in cur.fetchone())
    found = []
    for source in ("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT"):
        for offset in range(29, -1, -5):
            start = today - timedelta(days=offset)
            r = requests.get("https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
                             f"{key}/{source}/{area}/5/{start:%Y-%m-%d}", timeout=120)
            if not r.ok or not r.text.startswith("latitude"):
                raise SystemExit(f"FIRMS request failed: {r.status_code} {r.text[:200]}")
            found += [x for x in csv.DictReader(io.StringIO(r.text))
                      if x["confidence"] in ("n", "h")]

    tiles = [rasterio.open(p) for p in (ROOT / "data").glob("ESA_WorldCover*_Map.tif")]
    days = set()
    for x in found:
        lat, lon = float(x["latitude"]), float(x["longitude"])
        forest = any(t.bounds.left <= lon < t.bounds.right
                     and t.bounds.bottom <= lat < t.bounds.top
                     and next(t.sample([(lon, lat)]))[0] == 10 for t in tiles)
        if not forest:
            continue
        cur.execute("""SELECT g.cell_id FROM grid_cell g
                       JOIN sakarya_boundary b ON b.boundary_id = 1
                       WHERE ST_Covers(g.geom, ST_SetSRID(ST_MakePoint(%s, %s), 4326))
                         AND ST_Covers(b.geom, ST_SetSRID(ST_MakePoint(%s, %s), 4326))
                       ORDER BY g.cell_id LIMIT 1""", (lon, lat, lon, lat))
        cell = cur.fetchone()
        if cell:
            days.add((cell[0], x["acq_date"]))
    print(f"Recent forest fire cell-days: {len(days)}")
    return pd.Series([c for c, _ in days], dtype="int64").value_counts()


def main():
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    target = today + timedelta(days=1)
    model = final_model()
    weather = live_weather(today)

    with psycopg2.connect(DB) as con, con.cursor() as cur:
        cur.execute("""SELECT cell_id, forest_frac, ST_Y(ST_Centroid(geom)),
                              ST_X(ST_Centroid(geom))
                       FROM grid_cell
                       WHERE forest_frac > 0
                         AND cell_id IN (SELECT cell_id FROM sakarya_grid_cell)
                       ORDER BY cell_id""")
        cells = pd.DataFrame(cur.fetchall(), columns=["cell_id", "forest_frac", "lat", "lon"])

        points = np.array(POINTS)
        scale = np.cos(np.radians(40.7))
        nearest = ((cells["lat"].to_numpy()[:, None] - points[:, 0]) ** 2
                   + ((cells["lon"].to_numpy()[:, None] - points[:, 1]) * scale) ** 2).argmin(axis=1)
        x = weather.iloc[nearest].reset_index(drop=True)
        for name in ["forest_frac", "lat", "lon"]:
            x[name] = cells[name]
        angle = 2 * np.pi * target.day_of_year / 365.25
        x["season_sin"], x["season_cos"] = np.sin(angle), np.cos(angle)

        key = os.environ.get("FIRMS_MAP_KEY")
        if key:
            x["fires_past_30d"] = cells["cell_id"].map(recent_fires(cur, today, key)).fillna(0)
        else:
            x["fires_past_30d"] = 0
            print("WARNING: no FIRMS_MAP_KEY, so recent fires are set to zero.")

        columns = model.get_booster().feature_names
        score = model.predict_proba(x[columns].astype("float32"))[:, 1]

        # Compare with historical scores, so a low-risk day looks low on the map
        history = pd.read_parquet(DATA, columns=columns).sample(500_000, random_state=42)
        reference = np.sort(model.predict_proba(history)[:, 1])
        rank = np.searchsorted(reference, score) / len(reference)

        # Keep this forecast and its weather for the map's date picker
        out = ROOT / "data" / "processed" / "live"
        out.mkdir(parents=True, exist_ok=True)
        x.assign(cell_id=cells["cell_id"], rank=rank).to_parquet(
            out / f"{target.date()}.parquet", index=False)

        cur.execute("""CREATE TABLE IF NOT EXISTS risk_model (
                           cell_id int, target_date date, risk_rank real,
                           created_at timestamptz DEFAULT now(),
                           PRIMARY KEY (cell_id, target_date))""")
        execute_values(cur, """INSERT INTO risk_model (cell_id, target_date, risk_rank)
            VALUES %s ON CONFLICT (cell_id, target_date)
            DO UPDATE SET risk_rank = excluded.risk_rank, created_at = now()""",
            [(int(c), target.date(), float(v)) for c, v in zip(cells["cell_id"], rank)])

    print(f"Saved {len(cells):,} cells for {target.date()}. Median rank: {np.median(rank):.2f}")


if __name__ == "__main__":
    main()
