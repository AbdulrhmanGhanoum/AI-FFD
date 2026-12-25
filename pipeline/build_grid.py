"""Step 2: 1 km cells for the configured provinces. Safe to rerun; cell IDs never change."""
import json
import unicodedata

import psycopg2

from settings import CFG, DB, ROOT


def nfc(text):
    return unicodedata.normalize("NFC", text)


def main():
    area = CFG["area"]
    crs, size = int(area["grid_crs"]), int(area["cell_size_m"])
    geo = json.loads((ROOT / area["boundary_file"]).read_text(encoding="utf-8"))
    shapes = {nfc(f["properties"]["shapeName"]): f["geometry"] for f in geo["features"]}
    missing = [p for p in area["provinces"] if nfc(p) not in shapes]
    if missing:
        raise SystemExit(f"Not in the boundary file: {missing}")

    with psycopg2.connect(DB) as con, con.cursor() as cur:
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS pipe_province (
                name text PRIMARY KEY, geom geometry(MultiPolygon, 4326) NOT NULL);
            CREATE TABLE IF NOT EXISTS pipe_cell (
                cell_id int PRIMARY KEY, i int NOT NULL, j int NOT NULL,
                province text NOT NULL REFERENCES pipe_province(name),
                geom geometry(Polygon, 4326) NOT NULL,
                geom_utm geometry(Polygon, {crs}) NOT NULL);
            CREATE INDEX IF NOT EXISTS pipe_cell_geom_gix ON pipe_cell USING gist (geom);
        """)
        for name in area["provinces"]:
            cur.execute("""
                INSERT INTO pipe_province VALUES (%s, ST_Multi(ST_CollectionExtract(
                    ST_MakeValid(ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326)), 3)))
                ON CONFLICT (name) DO UPDATE SET geom = excluded.geom
            """, (name, json.dumps(shapes[nfc(name)])))

            # A cell belongs to the province that contains its centre
            cur.execute(f"""
                WITH p AS (SELECT ST_Transform(geom, {crs}) AS geom
                           FROM pipe_province WHERE name = %(name)s),
                parts AS MATERIALIZED (SELECT ST_Subdivide(geom, 128) AS geom FROM p),
                grid AS (SELECT g.i, g.j, g.geom
                         FROM p CROSS JOIN LATERAL ST_SquareGrid({size}, p.geom) g)
                INSERT INTO pipe_cell
                SELECT DISTINCT ON (grid.i, grid.j)
                       grid.i * 100000 + grid.j, grid.i, grid.j, %(name)s,
                       ST_Transform(grid.geom, 4326), grid.geom
                FROM grid
                JOIN parts ON ST_Covers(parts.geom, ST_Centroid(grid.geom))
                ON CONFLICT (cell_id) DO NOTHING
            """, {"name": name})
            print(f"{name}: {cur.rowcount:,} new cells")

        cur.execute("SELECT province, count(*) FROM pipe_cell GROUP BY 1 ORDER BY 2 DESC")
        print("\nCells per province:")
        for province, count in cur.fetchall():
            print(f"  {province}: {count:,}")
        cur.execute("SELECT count(*), min(cell_id), max(cell_id) FROM pipe_cell")
        total, low, high = cur.fetchone()
        print(f"Total: {total:,}  (IDs {low} to {high})")


if __name__ == "__main__":
    main()
