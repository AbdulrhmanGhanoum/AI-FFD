from pathlib import Path
import psycopg2
from fastapi import FastAPI
from fastapi.responses import FileResponse

app = FastAPI()
DB = "host=localhost dbname=aiffd user=postgres password=aiffd"
PAGE = Path(__file__).parent.parent / "web" / "index.html"

@app.get("/")
def home():
    return FileResponse(PAGE)

@app.get("/risk")
def risk():
    sql = """SELECT json_build_object('type','FeatureCollection',
               'features', coalesce(json_agg(ST_AsGeoJSON(t.*)::json), '[]'))
             FROM (SELECT g.geom, p.risk_prob FROM grid_cell g
                   JOIN risk_prediction p USING (cell_id)
                   WHERE g.forest_frac >= 0.2
  AND p.target_date = (SELECT max(target_date) FROM risk_prediction))) t"""
    with psycopg2.connect(DB) as con, con.cursor() as cur:
        cur.execute(sql)
        return cur.fetchone()[0]
