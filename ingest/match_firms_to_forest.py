from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

FIRMS_DIR = ROOT / "data" / "firms"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# FIND INPUT FILES
# --------------------------------------------------

csv_files = sorted(FIRMS_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No FIRMS CSV files found in {FIRMS_DIR}"
    )

raster_files = sorted(
    DATA_DIR.glob("ESA_WorldCover_10m_2021_v200_*_Map.tif")
)

if not raster_files:
    raise FileNotFoundError(
        f"No ESA WorldCover GeoTIFF files found in {DATA_DIR}"
    )

print("FIRMS files:")
for path in csv_files:
    print(" -", path.name)

print("\nWorldCover tiles:")
for path in raster_files:
    print(" -", path.name)


# --------------------------------------------------
# READ AND COMBINE FIRMS CSV FILES
# --------------------------------------------------

frames = []

for path in csv_files:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame["source_file"] = path.name
    frames.append(frame)

fires = pd.concat(frames, ignore_index=True)

# Normalize column names for checking
column_lookup = {
    str(column).strip().lower(): column
    for column in fires.columns
}

required_columns = [
    "latitude",
    "longitude",
    "acq_date"
]

missing = [
    column for column in required_columns
    if column not in column_lookup
]

if missing:
    raise ValueError(
        f"Missing required FIRMS columns: {missing}"
    )

fires["latitude"] = pd.to_numeric(
    fires[column_lookup["latitude"]],
    errors="coerce"
)

fires["longitude"] = pd.to_numeric(
    fires[column_lookup["longitude"]],
    errors="coerce"
)

fires["acq_date"] = pd.to_datetime(
    fires[column_lookup["acq_date"]],
    errors="coerce"
)

fires["year"] = fires["acq_date"].dt.year

valid_coordinates = (
    fires["latitude"].between(-90, 90)
    & fires["longitude"].between(-180, 180)
)

print("\nTotal FIRMS detections:", len(fires))
print("Valid coordinates:", int(valid_coordinates.sum()))
print("Invalid coordinates:", int((~valid_coordinates).sum()))


# --------------------------------------------------
# PREPARE LAND-COVER RESULTS
# --------------------------------------------------

count = len(fires)

landcover_codes = np.full(count, -1, dtype=np.int16)

forest_status = np.full(
    count,
    "outside_worldcover",
    dtype=object
)

matched_tile = np.full(
    count,
    "",
    dtype=object
)

forest_status[~valid_coordinates.to_numpy()] = (
    "invalid_coordinates"
)

latitudes = fires["latitude"].to_numpy()
longitudes = fires["longitude"].to_numpy()


# --------------------------------------------------
# MATCH FIRE POINTS TO WORLDCOVER RASTERS
# --------------------------------------------------

for raster_path in raster_files:

    print("\nProcessing tile:", raster_path.name)

    with rasterio.open(raster_path) as raster:

        if raster.crs is None:
            raise ValueError(
                f"Raster has no CRS: {raster_path.name}"
            )

        transformer = Transformer.from_crs(
            "EPSG:4326",
            raster.crs,
            always_xy=True
        )

        # Only process points not already matched
        candidate_indices = np.where(
            (forest_status == "outside_worldcover")
            & valid_coordinates.to_numpy()
        )[0]

        if len(candidate_indices) == 0:
            continue

        xs, ys = transformer.transform(
            longitudes[candidate_indices],
            latitudes[candidate_indices]
        )

        sample_indices = []
        sample_coordinates = []

        for original_index, x, y in zip(
            candidate_indices, xs, ys
        ):

            row, col = raster.index(x, y)

            if (
                0 <= row < raster.height
                and 0 <= col < raster.width
            ):
                sample_indices.append(original_index)
                sample_coordinates.append((x, y))

        print(
            "Fire points inside tile:",
            len(sample_indices)
        )

        if not sample_indices:
            continue

        samples = raster.sample(
            sample_coordinates,
            indexes=1,
            masked=True
        )

        for original_index, sample in zip(
            sample_indices, samples
        ):

            value = sample[0]

            if np.ma.is_masked(value):
                forest_status[original_index] = "nodata"
                continue

            if (
                raster.nodata is not None
                and value == raster.nodata
            ):
                forest_status[original_index] = "nodata"
                continue

            code = int(value)

            landcover_codes[original_index] = code

            matched_tile[original_index] = raster_path.name

            if code == 10:
                forest_status[original_index] = "forest"
            else:
                forest_status[original_index] = "non_forest"


# --------------------------------------------------
# ADD LAND-COVER CLASS NAMES
# --------------------------------------------------

class_names = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare or sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water bodies",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen"
}

fires["worldcover_class"] = pd.array(
    [
        code if code >= 0 else pd.NA
        for code in landcover_codes
    ],
    dtype="Int64"
)

fires["worldcover_label"] = [
    class_names.get(int(code), "Unknown class")
    if code >= 0 else "Unclassified"
    for code in landcover_codes
]

fires["forest_status"] = forest_status
fires["worldcover_tile"] = matched_tile


# --------------------------------------------------
# EXPORT RESULTS
# --------------------------------------------------

all_output = OUTPUT_DIR / "fires_with_landcover.csv"

forest_output = OUTPUT_DIR / "forest_fire_detections.csv"

fires.to_csv(
    all_output,
    index=False,
    encoding="utf-8-sig"
)

forest_fires = fires[
    fires["forest_status"] == "forest"
].copy()

forest_fires.to_csv(
    forest_output,
    index=False,
    encoding="utf-8-sig"
)


# --------------------------------------------------
# PRINT SUMMARY
# --------------------------------------------------

print("\n======================================")
print("FIRMS + WORLDCOVER PROCESSING COMPLETE")
print("======================================")

print("\nDetection classification:")
print(
    fires["forest_status"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nFire detections by year:")
print(
    fires.groupby("year", dropna=False)
    .size()
    .to_string()
)

print("\nForest detections by year:")
print(
    forest_fires.groupby("year", dropna=False)
    .size()
    .to_string()
)

print("\nOutput files:")
print(all_output)
print(forest_output)

print("\nNote: forest means WorldCover class 10 (Tree cover).")
print("Outside-tile detections are not classified as non-forest.")
