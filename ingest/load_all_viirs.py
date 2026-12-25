"""Load all VIIRS FIRMS archives into public.fire_detection_all (Sakarya only)."""
import csv
import hashlib
from pathlib import Path

import psycopg2
import rasterio
from psycopg2.extras import execute_values

ROOT = Path(__file__).resolve().parents[1]
DB = "host=localhost port=5433 dbname=aiffd_restore user=postgres password=aiffd"


def unique_files():
    """Return the FIRMS CSVs, skipping byte-identical copies."""
    seen = {}
    for path in sorted((ROOT / "data" / "firms").rglob("fire_archive_*.csv")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            print(f"Skipping {path.name}: identical to {seen[digest]}")
            continue
        seen[digest] = path.name
        yield path


def main():
    tiles = [rasterio.open(p) for p in sorted((ROOT / "data").rglob("ESA_WorldCover*_Map.tif"))]
    if not tiles:
        raise SystemExit("No WorldCover tiles found under data/")

    with psycopg2.connect(DB) as con, con.cursor() as cur:
        cur.execute("""SELECT ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom)
                       FROM sakarya_boundary WHERE boundary_id = 1""")
        west, south, east, north = cur.fetchone()

        rows = []
        for path in unique_files():
            kept = 0
            with path.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    lat, lon = float(r["latitude"]), float(r["longitude"])
                    if not (south <= lat <= north and west <= lon <= east):
                        continue
                    cover = None
                    for t in tiles:
                        b = t.bounds
                        if b.left <= lon < b.right and b.bottom <= lat < b.top:
                            cover = int(next(t.sample([(lon, lat)]))[0])
                            break
                    rows.append((r["acq_date"], r["acq_time"].zfill(4), lat, lon,
                                 r["satellite"], r["confidence"], float(r["frp"]),
                                 int(r["type"]), cover))
                    kept += 1
            print(f"{path.name}: {kept} detections in the Sakarya bounding box")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS fire_detection_all (
                cell_id int NOT NULL REFERENCES grid_cell(cell_id),
                acq_date date NOT NULL, acq_time varchar(4) NOT NULL,
                latitude double precision NOT NULL, longitude double precision NOT NULL,
                satellite text NOT NULL, confidence text, frp real,
                type smallint NOT NULL, worldcover_class smallint,
                UNIQUE (satellite, acq_date, acq_time, latitude, longitude));
            CREATE TEMP TABLE staging (
                acq_date date, acq_time varchar(4),
                latitude double precision, longitude double precision,
                satellite text, confidence text, frp real,
                type smallint, worldcover_class smallint) ON COMMIT DROP;
        """)
        execute_values(cur, "INSERT INTO staging VALUES %s", rows, page_size=5000)
        cur.execute("""
            INSERT INTO fire_detection_all
            SELECT g.cell_id, s.*
            FROM staging s
            JOIN sakarya_boundary b ON b.boundary_id = 1
             AND ST_Covers(b.geom, ST_SetSRID(ST_MakePoint(s.longitude, s.latitude), 4326))
            JOIN LATERAL (
                SELECT cell_id FROM grid_cell
                WHERE ST_Covers(geom, ST_SetSRID(ST_MakePoint(s.longitude, s.latitude), 4326))
                ORDER BY cell_id LIMIT 1) g ON TRUE
            ON CONFLICT DO NOTHING
        """)
        print("New rows inserted:", cur.rowcount)

        cur.execute("""
            SELECT extract(year FROM acq_date)::int,
                   count(DISTINCT (cell_id, acq_date)) FILTER (WHERE type = 0 AND satellite = 'SNPP'),
                   count(DISTINCT (cell_id, acq_date)) FILTER (WHERE type = 0 AND satellite IN ('SNPP','N20')),
                   count(DISTINCT (cell_id, acq_date)) FILTER (WHERE type = 0),
                   count(*) FILTER (WHERE type <> 0)
            FROM fire_detection_all
            WHERE worldcover_class = 10 AND confidence IN ('n','h')
            GROUP BY 1 ORDER BY 1
        """)
        print("\nForest, nominal/high confidence")
        print("year | SNPP days | SNPP+N20 days | all days | excluded non-type-0 detections")
        for row in cur.fetchall():
            print(" | ".join(str(v) for v in row))

    for t in tiles:
        t.close()


if __name__ == "__main__":
    main()
