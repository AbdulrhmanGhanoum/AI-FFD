"""Sakarya only: add 2026, test the current model on it, then retrain on 2021-2026."""
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
import rasterio
from psycopg2.extras import execute_values
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DB = "host=localhost port=5433 dbname=aiffd_restore user=postgres password=aiffd"
FIRMS = ROOT / "data" / "firms"
OUT = ROOT / "data" / "processed" / "training_2021_2026.parquet"


def query(cur, sql):
    cur.execute(sql)
    return pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])


def load_weather(cur):
    path = ROOT / "data" / "weather_downloads" / "era5_sakarya_2026.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [["era5_2026"] + [v or None for v in r[1:]] for r in reader]
    execute_values(cur, """INSERT INTO weather_daily (source, lat, lon, weather_date,
        temp_max_c, humidity_mean_pct, wind_speed_max_ms, wind_direction_dominant_deg,
        precipitation_sum_mm, surface_pressure_mean_hpa)
        VALUES %s ON CONFLICT DO NOTHING""", rows, page_size=5000)


def fires_2026(cur, last_day):
    """Forest cell-days from SNPP and NOAA-20 files (archive and near-real-time)."""
    # Places that the archive has marked as something other than vegetation fire
    static = set()
    for path in FIRMS.glob("fire_archive_*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r["type"] != "0":
                    static.add((round(float(r["latitude"]) / 0.004),
                                round(float(r["longitude"]) / 0.004)))

    found = []
    print("2026 fire files used:")
    for path in sorted(FIRMS.glob("fire_*.csv")):
        if not any(tag in path.name for tag in ("_SV-", "_J1V-")):
            continue
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["acq_date"] >= "2026-01-01"]
        if not rows:
            continue
        dates = sorted(r["acq_date"] for r in rows)
        print(f"  {path.name}: {dates[0]} to {dates[-1]}")
        for r in rows:
            lat, lon = float(r["latitude"]), float(r["longitude"])
            if r["confidence"][:1].lower() not in ("n", "h") or r["acq_date"] > last_day:
                continue
            if "type" in r and r["type"] != "0":
                continue
            if "type" not in r and (round(lat / 0.004), round(lon / 0.004)) in static:
                continue
            found.append((lat, lon, r["acq_date"]))

    tiles = [rasterio.open(p) for p in (ROOT / "data").glob("ESA_WorldCover*_Map.tif")]
    days = set()
    for lat, lon, day in set(found):
        cur.execute("""SELECT g.cell_id FROM grid_cell g
                       JOIN sakarya_boundary b ON b.boundary_id = 1
                       WHERE ST_Covers(g.geom, ST_SetSRID(ST_MakePoint(%s, %s), 4326))
                         AND ST_Covers(b.geom, ST_SetSRID(ST_MakePoint(%s, %s), 4326))
                       ORDER BY g.cell_id LIMIT 1""", (lon, lat, lon, lat))
        cell = cur.fetchone()
        if cell and any(t.bounds.left <= lon < t.bounds.right
                        and t.bounds.bottom <= lat < t.bounds.top
                        and next(t.sample([(lon, lat)]))[0] == 10 for t in tiles):
            days.add((cell[0], day))
    return pd.DataFrame(sorted(days), columns=["cell_id", "day"])


def build():
    with psycopg2.connect(DB) as con, con.cursor() as cur:
        load_weather(cur)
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
            FROM weather_daily WHERE source IN ('era5_daily', 'era5_2026')""")
        old = query(cur, """
            SELECT DISTINCT cell_id, acq_date AS day FROM fire_detection_all
            WHERE worldcover_class = 10 AND confidence IN ('n','h') AND type = 0
              AND satellite IN ('SNPP','N20') AND acq_date < '2026-01-01'""")
        weather["day"] = pd.to_datetime(weather["day"])
        new = fires_2026(cur, str(weather["day"].max().date()))

    fires = pd.concat([old, new], ignore_index=True)
    fires["day"] = pd.to_datetime(fires["day"])
    wide = weather.pivot(index="day", columns=["lat", "lon"]).sort_index()
    days = wide.index
    if len(days) != (days[-1] - days[0]).days + 1 or wide.isna().any().any():
        raise SystemExit("Weather has gaps or missing values. Nothing was trained.")
    points = np.array(wide["temp"].columns.tolist(), dtype=float)
    if len(points) != 120:
        raise SystemExit(f"Expected 120 weather points, found {len(points)}.")

    f = {name: wide[name] for name in ["temp", "humidity", "wind", "rain", "pressure"]}
    f["wind_sin"] = np.sin(np.radians(wide["wind_dir"]))
    f["wind_cos"] = np.cos(np.radians(wide["wind_dir"]))
    for n in (7, 30):
        f[f"rain_{n}d"] = wide["rain"].rolling(n).sum()
        f[f"temp_{n}d"] = wide["temp"].rolling(n).mean()
        f[f"humidity_{n}d"] = wide["humidity"].rolling(n).mean()
    f = {k: v.to_numpy(dtype="float32") for k, v in f.items()}

    scale = np.cos(np.radians(40.7))
    nearest = ((cells["lat"].to_numpy()[:, None] - points[:, 0]) ** 2
               + ((cells["lon"].to_numpy()[:, None] - points[:, 1]) * scale) ** 2).argmin(axis=1)
    fire = np.zeros((len(days), len(cells)), dtype="int8")
    d = days.get_indexer(fires["day"])
    c = pd.Index(cells["cell_id"]).get_indexer(fires["cell_id"])
    fire[d[(d >= 0) & (c >= 0)], c[(d >= 0) & (c >= 0)]] = 1
    past30 = pd.DataFrame(fire).rolling(30, min_periods=1).sum().to_numpy("float32")

    t = np.arange(29, len(days) - 1)
    n_cells = len(cells)
    table = pd.DataFrame({"day": np.repeat(days[t], n_cells),
                          "cell_id": np.tile(cells["cell_id"].to_numpy("int32"), len(t))})
    for name, values in f.items():
        table[name] = values[np.ix_(t, nearest)].ravel()
    for name in ["forest_frac", "lat", "lon"]:
        table[name] = np.tile(cells[name].to_numpy("float32"), len(t))
    angle = 2 * np.pi * (days[t + 1].dayofyear.to_numpy() / 365.25)
    table["season_sin"] = np.repeat(np.sin(angle).astype("float32"), n_cells)
    table["season_cos"] = np.repeat(np.cos(angle).astype("float32"), n_cells)
    table["fires_past_30d"] = past30[t].ravel()
    table["fire_next_day"] = fire[t + 1].ravel()
    table.to_parquet(OUT, index=False)
    print(f"Saved {len(table):,} rows, last predicted day {days[-1].date()}")
    return table


def train(x, y):
    model = XGBClassifier(
        tree_method="hist", device="cuda", n_estimators=300, max_depth=4,
        learning_rate=0.03, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=5, scale_pos_weight=math.sqrt((len(y) - y.sum()) / y.sum()),
        random_state=42)
    model.fit(x, y)
    model.get_booster().set_param({"device": "cpu"})
    return model


def main():
    table = build()
    year = (table["day"] + pd.Timedelta(days=1)).dt.year
    features = [c for c in table.columns if c not in ("day", "cell_id", "fire_next_day")]
    past, test = year <= 2025, year == 2026
    truth = table.loc[test, "fire_next_day"]
    total = int(truth.sum())
    print("\nPositives by year:")
    print(table.groupby(year)["fire_next_day"].sum().to_string())
    print(f"(2021-2025 should total 248, got {int(table.loc[past, 'fire_next_day'].sum())})")
    if total == 0:
        raise SystemExit("No 2026 forest fires found, so there is nothing to test.")

    # Test on 2026 using only 2021-2025 for training
    current = XGBClassifier()
    current.load_model(ROOT / "models" / "xgb_final.json")
    current.set_params(device="cpu")
    season = ["season_sin", "season_cos", "temp"]
    history = (table.groupby("cell_id")["fire_next_day"].cumsum() - table["fire_next_day"])[test]
    scores = {
        "current model": current.predict_proba(table.loc[test, features])[:, 1],
        "season + temperature": train(table.loc[past, season], table.loc[past, "fire_next_day"])
        .predict_proba(table.loc[test, season])[:, 1],
        "past fire history": history.to_numpy(),
    }
    per_day = table["cell_id"].nunique()
    data = table.loc[test, ["day"]].assign(r=np.random.default_rng(42).random(int(test.sum())))
    print(f"\n=== Test on 2026: {total} positives ===")
    print("model | PR-AUC / base rate | ROC-AUC | caught top 1% | 5% | 10%")
    for name, score in scores.items():
        order = data.assign(s=score).sort_values(["day", "s", "r"],
                                                 ascending=[True, False, True])
        rank = order.groupby("day").cumcount().sort_index()
        caught = [int(truth[rank < math.ceil(p * per_day)].sum()) for p in (0.01, 0.05, 0.10)]
        print(f"{name} | {average_precision_score(truth, score) / truth.mean():.1f}x | "
              f"{roc_auc_score(truth, score):.3f} | " + " | ".join(f"{c}/{total}" for c in caught))

    # New model on everything, saved beside the old one
    train(table[features], table["fire_next_day"]).save_model(ROOT / "models" / "xgb_2026.json")
    print("\nSaved models\\xgb_2026.json (xgb_final.json is unchanged)")


if __name__ == "__main__":
    main()
