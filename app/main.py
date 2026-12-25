import json
import sys
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from settings import CFG, DB  # noqa: E402

app = FastAPI()
PAGE = ROOT / "web" / "index.html"
DATA = ROOT / "data" / "processed" / "training_era5.parquet"
DATA_2026 = ROOT / "data" / "processed" / "training_2021_2026.parquet"
LIVE = ROOT / "data" / "processed" / "live"
FIRST, LAST = date(2023, 1, 1), date(2026, 12, 18) 
WEATHER = ["temp", "humidity", "wind", "rain", "rain_7d", "rain_30d"]


@app.get("/")
def home():
    return FileResponse(PAGE)


@app.get("/cells")
def cells():
    """Cell outlines and land cover, loaded once by the page."""
    sql = """
        WITH c AS (
            SELECT g.geom, g.cell_id,
                   coalesce(l.tree >= %s::real AND l.built < %s::real, false) AS eligible,
                   round((l.tree * 100)::numeric) AS tree_pct,
                   round((l.built * 100)::numeric) AS built_pct
            FROM grid_cell g
            LEFT JOIN LATERAL (SELECT cell_id FROM pipe_cell p
                 WHERE ST_Covers(p.geom, ST_Centroid(g.geom)) LIMIT 1) p ON TRUE
            LEFT JOIN pipe_landcover l ON l.cell_id = p.cell_id
            WHERE g.cell_id IN (SELECT cell_id FROM sakarya_grid_cell))
        SELECT json_build_object('type', 'FeatureCollection',
               'features', coalesce(json_agg(ST_AsGeoJSON(c.*)::json), '[]'))::text FROM c"""
    rule = CFG["eligibility"]
    with psycopg2.connect(DB) as con, con.cursor() as cur:
        cur.execute(sql, (rule["min_tree"], rule["max_built"]))
        return Response(cur.fetchone()[0], media_type="application/json")


def live_dates():
    return sorted(p.stem for p in LIVE.glob("*.parquet"))


@app.get("/dates")
def dates():
    return {"first": FIRST.isoformat(), "last": LAST.isoformat(), "live": live_dates()}


@lru_cache(maxsize=None)
def model_and_reference(year):
    model = XGBClassifier()
    name = "xgb_final.json" if year == 2026 else f"xgb_test{year}.json"
    model.load_model(ROOT / "models" / name)
    model.set_params(device="cpu")
    columns = model.get_booster().feature_names
    history = pd.read_parquet(DATA, columns=columns).sample(500_000, random_state=42)
    return model, columns, np.sort(model.predict_proba(history)[:, 1])


@app.get("/risk")
def risk(date_: str = ""):
    try:
        target = date.fromisoformat(date_)
    except ValueError:
        raise HTTPException(400, "Use a date like 2025-07-15")

    if target.isoformat() in live_dates():
        frame = pd.read_parquet(LIVE / f"{target.isoformat()}.parquet")
        mode, fire = "forecast", None
    elif FIRST <= target <= LAST:
        day = pd.Timestamp(target - timedelta(days=1))
        source = DATA_2026 if target.year == 2026 else DATA
        frame = pd.read_parquet(source, filters=[("day", "==", day)])
        model, columns, reference = model_and_reference(target.year)
        scores = model.predict_proba(frame[columns])[:, 1]
        frame["rank"] = np.searchsorted(reference, scores) / len(reference)
        mode, fire = "replay", frame["fire_next_day"].tolist()
    else:
        raise HTTPException(404, "No data for that date")

    values = frame[["rank"] + WEATHER].astype(float).round(3).values.tolist()
    result = {
        "date": target.isoformat(), "mode": mode,
        "weather": {k: round(float(frame[k].mean()), 1) for k in WEATHER},
        "columns": ["rank"] + WEATHER,
        "cells": dict(zip(frame["cell_id"].astype(int).tolist(), values)),
        "fires": None if fire is None else
                 [int(c) for c, f in zip(frame["cell_id"], fire) if f],
    }
    return Response(json.dumps(result), media_type="application/json")
