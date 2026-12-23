from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter

kml_path = Path("data/boundaries/extracted/doc.kml")

if not kml_path.exists():
    raise FileNotFoundError(f"File not found: {kml_path}")

tree = ET.parse(kml_path)
root = tree.getroot()

def tag_name(element):
    return element.tag.split("}")[-1]

geometry_types = {
    "Point", "LineString", "LinearRing",
    "Polygon", "MultiGeometry", "Model",
    "Track", "MultiTrack"
}

placemarks = [
    element for element in root.iter()
    if tag_name(element) == "Placemark"
]

type_counts = Counter()
all_coordinates = []
placemark_info = []

for placemark in placemarks:
    name = next(
        (
            (child.text or "").strip()
            for child in placemark.iter()
            if tag_name(child) == "name"
        ),
        "(unnamed)"
    )

    types = [
        tag_name(element)
        for element in placemark.iter()
        if tag_name(element) in geometry_types
    ]

    type_counts.update(types)

    coordinate_count = 0

    for element in placemark.iter():
        if tag_name(element) != "coordinates" or not element.text:
            continue

        for item in element.text.split():
            values = item.split(",")

            if len(values) < 2:
                continue

            try:
                lon = float(values[0])
                lat = float(values[1])
            except ValueError:
                continue

            all_coordinates.append((lon, lat))
            coordinate_count += 1

    placemark_info.append({
        "name": name,
        "types": sorted(set(types)),
        "coordinates": coordinate_count
    })

print("\n========== SAKARYA KML INSPECTION ==========")
print("File:", kml_path)
print("File size:", kml_path.stat().st_size, "bytes")
print("Placemark count:", len(placemarks))

print("\nGeometry type counts:")
for geometry_type, count in sorted(type_counts.items()):
    print(f"  {geometry_type}: {count}")

print("\nCoordinate pairs:", len(all_coordinates))

if all_coordinates:
    longitudes = [point[0] for point in all_coordinates]
    latitudes = [point[1] for point in all_coordinates]

    print("\nGeographic bounds (EPSG:4326):")
    print("  Minimum longitude:", min(longitudes))
    print("  Maximum longitude:", max(longitudes))
    print("  Minimum latitude:", min(latitudes))
    print("  Maximum latitude:", max(latitudes))

print("\nPlacemark details:")
for item in placemark_info[:20]:
    print(
        f"  Name: {item['name']} | "
        f"Types: {item['types']} | "
        f"Coordinates: {item['coordinates']}"
    )

print("\n========== END INSPECTION ==========")
