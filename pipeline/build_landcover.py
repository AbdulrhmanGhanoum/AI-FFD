"""Step 3: land-cover shares per cell, then compare eligibility thresholds (nothing fixed yet)."""
import csv

import numpy as np
import pandas as pd
import psycopg2
import rasterio
from psycopg2.extras import execute_values
from pyproj import Transformer
from rasterio.windows import from_bounds

from settings import CFG, DB, ROOT

SIZE = CFG["area"]["cell_size_m"]
TO_UTM = Transformer.from_crs(4326, CFG["area"]["grid_crs"], always_xy=True)
CLASSES = {"tree": 10, "shrub": 20, "grass": 30, "crop": 40, "built": 50, "water": 80}
STEP = 1 / 3000  # sample spacing in degrees (about 30 m)


def cell_ids(lon, lat):
    x, y = TO_UTM.transform(lon, lat)
    return (np.floor(x / SIZE).astype("int64") * 100000
            + np.floor(y / SIZE).astype("int64"))


def shares(tiles, ids, west, south, east, north):
    counts = np.zeros((len(ids), len(CLASSES) + 1), dtype="int64")  # last column: all samples
    for tile in tiles:
        b = tile.bounds
        left, right = max(west, b.left), min(east, b.right)
        low, high = max(south, b.bottom), min(north, b.top)
        if left >= right or low >= high:
            continue
        print("Reading", tile.name.replace("\\", "/").split("/")[-1])
        for bottom in np.arange(low, high, 0.1):
            top = min(bottom + 0.1, high)
            height, width = round((top - bottom) / STEP), round((right - left) / STEP)
            if height == 0:
                continue
            data = tile.read(1, window=from_bounds(left, bottom, right, top, tile.transform),
                             out_shape=(height, width))
            lon = left + (np.arange(width) + 0.5) * (right - left) / width
            lat = top - (np.arange(height) + 0.5) * (top - bottom) / height
            lon, lat = np.meshgrid(lon, lat)
            found = cell_ids(lon.ravel(), lat.ravel())
            pos = np.minimum(np.searchsorted(ids, found), len(ids) - 1)
            values = data.ravel()
            keep = (ids[pos] == found) & (values != 0)
            pos, values = pos[keep], values[keep]
            for k, code in enumerate(CLASSES.values()):
                counts[:, k] += np.bincount(pos[values == code], minlength=len(ids))
            counts[:, -1] += np.bincount(pos, minlength=len(ids))
    table = pd.DataFrame(counts[:, :-1] / np.maximum(counts[:, -1:], 1), columns=list(CLASSES))
    table.insert(0, "cell_id", ids)
    table["samples"] = counts[:, -1]
    return table


def fire_days(tiles, ids, west, south, east, north):
    """2021-2024 vegetation fire cell-days, with the land cover at each detection."""
    rule = CFG["labels"]
    found = []
    for path in sorted((ROOT / "data" / "firms").glob("fire_archive_*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if (r["satellite"] in rule["satellites"] and r["confidence"] in rule["confidence"]
                        and int(r["type"]) == rule["detection_type"]
                        and "2021" <= r["acq_date"][:4] <= "2024"):
                    lat, lon = float(r["latitude"]), float(r["longitude"])
                    if south <= lat <= north and west <= lon <= east:
                        found.append((lon, lat, r["acq_date"]))
    fires = pd.DataFrame(found, columns=["lon", "lat", "day"]).drop_duplicates()
    fires["cell_id"] = cell_ids(fires.lon.to_numpy(), fires.lat.to_numpy())
    fires = fires[fires.cell_id.isin(ids)].reset_index(drop=True)
    fires["forest"] = False
    for tile in tiles:
        b = tile.bounds
        inside = ((fires.lon >= b.left) & (fires.lon < b.right)
                  & (fires.lat >= b.bottom) & (fires.lat < b.top))
        points = fires[inside]
        if points.empty:
            continue
        fires.loc[inside, "forest"] = [
            v[0] == rule["worldcover_class"] for v in tile.sample(zip(points.lon, points.lat))]
    return fires


def main():
    tiles = [rasterio.open(p) for p in sorted((ROOT / "data").glob("ESA_WorldCover*_Map.tif"))]
    with psycopg2.connect(DB) as con, con.cursor() as cur:
        cur.execute("SELECT cell_id FROM pipe_cell ORDER BY cell_id")
        ids = np.array([r[0] for r in cur.fetchall()], dtype="int64")
        cur.execute("SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) "
                    "FROM (SELECT ST_Extent(geom) AS e FROM pipe_cell) t")
        bounds = cur.fetchone()

        cover = shares(tiles, ids, *bounds)
        cur.execute("""CREATE TABLE IF NOT EXISTS pipe_landcover (
            cell_id int PRIMARY KEY REFERENCES pipe_cell,
            tree real, shrub real, grass real, crop real, built real, water real)""")
        rows = [(int(r.cell_id), *(float(getattr(r, c)) for c in CLASSES))
                for r in cover.itertuples()]
        execute_values(cur, """INSERT INTO pipe_landcover VALUES %s
            ON CONFLICT (cell_id) DO UPDATE SET tree = excluded.tree, shrub = excluded.shrub,
                grass = excluded.grass, crop = excluded.crop, built = excluded.built,
                water = excluded.water""", rows, page_size=5000)

    fires = fire_days(tiles, ids, *bounds)
    fires = fires.merge(cover, on="cell_id")
    forest = fires[fires.forest].drop_duplicates(["cell_id", "day"])
    anyland = fires.drop_duplicates(["cell_id", "day"])

    print(f"\nCells: {len(cover):,}, without land-cover data: {(cover.samples == 0).sum()}")
    print(f"2021-2024 fire cell-days: {len(forest)} on tree cover, {len(anyland)} on any cover")
    print("\nvegetation | min | built below | cells kept | tree-cover fire days | any-cover fire days")
    for label, columns in (("tree", ["tree"]), ("tree+shrub", ["tree", "shrub"])):
        for minimum in (0.1, 0.2, 0.3):
            for built in (0.2, 0.3, 0.5):
                def keep(frame):
                    return (frame[columns].sum(axis=1) >= minimum) & (frame.built < built)
                cells = int(keep(cover).sum())
                print(f"{label} | {minimum} | {built} | {cells:,} ({cells / len(cover):.0%}) | "
                      f"{int(keep(forest).sum())} | {int(keep(anyland).sum())}")


if __name__ == "__main__":
    main()
