"""Store the share of each grid cell that is forest (ESA WorldCover 2021, class 10 = tree cover).
Put the N39E027 and N39E030 map tiles in data/, then run: python ingest/forest_mask.py"""
import json
import psycopg2
from psycopg2.extras import execute_batch
from rasterio.merge import merge
from rasterstats import zonal_stats

DB = "host=localhost port=5433 dbname=aiffd_restore user=postgres password=aiffd"
TILES = [f"data/ESA_WorldCover_10m_2021_v200_{t}_Map.tif" for t in ("N39E027", "N39E030")]

with psycopg2.connect(DB) as con, con.cursor() as cur:
    cur.execute("ALTER TABLE grid_cell ADD COLUMN IF NOT EXISTS forest_frac real")
    cur.execute("SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) "
                "FROM (SELECT ST_Extent(geom) e FROM grid_cell) x")
    img, transform = merge(TILES, bounds=cur.fetchone())
    cur.execute("SELECT cell_id, ST_AsGeoJSON(geom) FROM grid_cell ORDER BY cell_id")
    cells = cur.fetchall()
    stats = zonal_stats([json.loads(g) for _, g in cells], img[0], affine=transform,
                        categorical=True, nodata=0)
    rows = [(s.get(10, 0) / max(sum(s.values()), 1), cell_id)
            for (cell_id, _), s in zip(cells, stats)]
    execute_batch(cur, "UPDATE grid_cell SET forest_frac=%s WHERE cell_id=%s", rows)
    print(sum(f >= 0.2 for f, _ in rows), "forest cells out of", len(rows))
