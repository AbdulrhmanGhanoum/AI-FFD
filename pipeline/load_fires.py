"""Step 4: check FIRMS coverage, load detections onto the new grid, count forest fire days."""
import csv

import numpy as np
import pandas as pd
import psycopg2
import rasterio
from psycopg2.extras import execute_values
from pyproj import Transformer

from settings import CFG, DB, ROOT

SIZE = CFG["area"]["cell_size_m"]
TO_UTM = Transformer.from_crs(4326, CFG["area"]["grid_crs"], always_xy=True)


def main():
    with psycopg2.connect(DB) as con, con.cursor() as cur:
        cur.execute("SELECT cell_id FROM pipe_cell")
        ids = [r[0] for r in cur.fetchall()]
        cur.execute("SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) "
                    "FROM (SELECT ST_Extent(geom) AS e FROM pipe_cell) t")
        west, south, east, north = cur.fetchone()
    print(f"Provinces span lat {south:.2f} to {north:.2f}, lon {west:.2f} to {east:.2f}")

    parts = []
    for path in sorted((ROOT / "data" / "firms").glob("fire_archive_*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as f:
            d = pd.DataFrame(csv.DictReader(f))
        d["latitude"], d["longitude"] = d.latitude.astype(float), d.longitude.astype(float)
        covers = (d.latitude.min() <= south and d.latitude.max() >= north
                  and d.longitude.min() <= west and d.longitude.max() >= east)
        print(f"{path.name}: {d.satellite.iloc[0]}, {d.acq_date.min()} to {d.acq_date.max()}, "
              f"spans the provinces: {'yes' if covers else 'NO'}")
        parts.append(d[d.latitude.between(south, north) & d.longitude.between(west, east)])

    key = ["satellite", "acq_date", "acq_time", "latitude", "longitude"]
    fires = pd.concat(parts).drop_duplicates(key).reset_index(drop=True)
    x, y = TO_UTM.transform(fires.longitude.to_numpy(), fires.latitude.to_numpy())
    fires["cell_id"] = (np.floor(x / SIZE).astype("int64") * 100000
                        + np.floor(y / SIZE).astype("int64"))
    fires = fires[fires.cell_id.isin(ids)].reset_index(drop=True)

    fires["cover"] = 0
    for tile_path in sorted((ROOT / "data").glob("ESA_WorldCover*_Map.tif")):
        with rasterio.open(tile_path) as tile:
            b = tile.bounds
            inside = ((fires.longitude >= b.left) & (fires.longitude < b.right)
                      & (fires.latitude >= b.bottom) & (fires.latitude < b.top))
            points = fires[inside]
            if points.empty:
                continue
            fires.loc[inside, "cover"] = [
                int(v[0]) for v in tile.sample(zip(points.longitude, points.latitude))]

    rows = [(r.satellite, r.acq_date, r.acq_time.zfill(4), float(r.latitude),
             float(r.longitude), r.confidence, int(r.type), int(r.cover), int(r.cell_id))
            for r in fires.itertuples()]
    rule, area = CFG["labels"], CFG["eligibility"]
    with psycopg2.connect(DB) as con, con.cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS pipe_fire (
            satellite text, acq_date date, acq_time text, latitude double precision,
            longitude double precision, confidence text, type smallint, cover smallint,
            cell_id int NOT NULL REFERENCES pipe_cell,
            PRIMARY KEY (satellite, acq_date, acq_time, latitude, longitude))""")
        execute_values(cur, "INSERT INTO pipe_fire VALUES %s ON CONFLICT DO NOTHING",
                       rows, page_size=5000)
        print(f"\nDetections in the provinces: {len(rows):,} ({cur.rowcount} added in last batch)")
        cur.execute("""CREATE OR REPLACE VIEW pipe_eligible_cell AS
            SELECT c.cell_id, c.province FROM pipe_cell c JOIN pipe_landcover l USING (cell_id)
            WHERE l.tree >= %s::real AND l.built < %s::real""",
                    (area["min_tree"], area["max_built"]))
        cur.execute("""
            SELECT e.province, extract(year FROM f.acq_date)::int,
                   count(DISTINCT (f.cell_id, f.acq_date))
            FROM pipe_fire f JOIN pipe_eligible_cell e USING (cell_id)
            WHERE f.satellite = ANY(%s) AND f.confidence = ANY(%s)
              AND f.type = %s AND f.cover = %s
              AND f.acq_date BETWEEN %s AND %s
            GROUP BY 1, 2""",
                    (rule["satellites"], rule["confidence"], rule["detection_type"],
                     rule["worldcover_class"], CFG["dates"]["start"], CFG["dates"]["end"]))
        counts = pd.DataFrame(cur.fetchall(), columns=["province", "year", "days"])
        cur.execute("SELECT count(*) FROM pipe_eligible_cell")
        print(f"Eligible cells (tree >= {area['min_tree']}, built < {area['max_built']}): "
              f"{cur.fetchone()[0]:,}")

    table = counts.pivot_table(index="province", columns="year", values="days",
                               aggfunc="sum", fill_value=0)
    table = table.reindex(CFG["area"]["provinces"], fill_value=0)
    table["total"] = table.sum(axis=1)
    table.loc["ALL"] = table.sum()
    print("\nForest fire cell-days per province and year:")
    print(table.astype(int).to_string())


if __name__ == "__main__":
    main()
