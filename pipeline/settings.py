"""Load config.toml for every pipeline script. Run directly to check the setup."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

with (ROOT / "config.toml").open("rb") as f:
    CFG = tomllib.load(f)

_db = CFG["database"]
DB = (f"host={_db['host']} port={_db['port']} dbname={_db['name']} "
      f"user={_db['user']} password={_db['password']}")

if __name__ == "__main__":
    import psycopg2

    with psycopg2.connect(DB) as con, con.cursor() as cur:
        cur.execute("SELECT current_database(), postgis_version()")
        print("Database:", cur.fetchone())
    print("Provinces:", ", ".join(CFG["area"]["provinces"]))
    boundary = ROOT / CFG["area"]["boundary_file"]
    print("Boundary file:", "found" if boundary.exists() else "MISSING", boundary)
    tiles = sorted(p.name for p in (ROOT / "data").glob("ESA_WorldCover*_Map.tif"))
    print("WorldCover tiles:", len(tiles))
    print("FIRMS files:", len(list((ROOT / "data" / "firms").glob("fire_archive_*.csv"))))
