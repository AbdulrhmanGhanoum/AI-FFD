from pathlib import Path
import xml.etree.ElementTree as ET

import psycopg2


ROOT = Path(__file__).resolve().parents[1]
KML_FILE = ROOT / "data" / "boundaries" / "extracted" / "doc.kml"

DB = "host=localhost port=5433 dbname=aiffd_restore user=postgres password=aiffd"


def local_name(tag):
    return tag.split("}")[-1]


def parse_ring(boundary):
    coordinates_element = next(
        (
            element
            for element in boundary.iter()
            if local_name(element.tag) == "coordinates"
        ),
        None
    )

    if coordinates_element is None or not coordinates_element.text:
        raise ValueError("Polygon boundary has no coordinates.")

    points = []

    for item in coordinates_element.text.split():
        values = item.split(",")

        if len(values) < 2:
            continue

        lon = float(values[0])
        lat = float(values[1])

        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError(f"Invalid coordinate: {lon}, {lat}")

        points.append((lon, lat))

    if len(points) < 3:
        raise ValueError("A polygon ring has fewer than 3 vertices.")

    if points[0] != points[-1]:
        points.append(points[0])

    return points


def ring_to_wkt(points):
    return "(" + ", ".join(
        f"{lon:.12f} {lat:.12f}"
        for lon, lat in points
    ) + ")"


def extract_polygon_wkt(path):
    if not path.exists():
        raise FileNotFoundError(f"KML not found: {path}")

    root = ET.parse(path).getroot()

    polygon_elements = [
        element
        for element in root.iter()
        if local_name(element.tag) == "Polygon"
    ]

    if not polygon_elements:
        raise ValueError("No Polygon geometry found in the KML.")

    multipolygon_parts = []

    for polygon in polygon_elements:

        boundaries = [
            child
            for child in polygon
            if local_name(child.tag) in (
                "outerBoundaryIs",
                "innerBoundaryIs"
            )
        ]

        outer_rings = []
        inner_rings = []

        for boundary in boundaries:
            ring = parse_ring(boundary)

            if local_name(boundary.tag) == "outerBoundaryIs":
                outer_rings.append(ring)
            else:
                inner_rings.append(ring)

        if len(outer_rings) != 1:
            raise ValueError(
                "Expected exactly one outer ring per polygon."
            )

        all_rings = outer_rings + inner_rings

        polygon_wkt = "(" + ", ".join(
            ring_to_wkt(ring)
            for ring in all_rings
        ) + ")"

        multipolygon_parts.append(polygon_wkt)

    return "MULTIPOLYGON(" + ", ".join(multipolygon_parts) + ")"


def main():
    print("Reading Sakarya KML...")
    wkt = extract_polygon_wkt(KML_FILE)

    print("Polygon extracted.")
    print("Connecting to PostgreSQL...")

    with psycopg2.connect(DB) as connection:
        with connection.cursor() as cursor:

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS public.sakarya_boundary (
                    boundary_id SMALLINT PRIMARY KEY,
                    name TEXT NOT NULL,
                    geom geometry(MultiPolygon, 4326) NOT NULL
                );
            """)

            cursor.execute("""
                INSERT INTO public.sakarya_boundary
                    (boundary_id, name, geom)
                VALUES (
                    1,
                    'Sakarya',
                    ST_Multi(
                        ST_CollectionExtract(
                            ST_MakeValid(
                                ST_GeomFromText(%s, 4326)
                            ),
                            3
                        )
                    )
                )
                ON CONFLICT (boundary_id)
                DO UPDATE SET
                    name = EXCLUDED.name,
                    geom = EXCLUDED.geom;
            """, (wkt,))

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS
                    sakarya_boundary_geom_gix
                ON public.sakarya_boundary
                USING GIST (geom);
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS
                    grid_cell_geom_gix
                ON public.grid_cell
                USING GIST (geom);
            """)

            cursor.execute("""
                SELECT
                    ST_IsValid(geom),
                    ST_IsEmpty(geom),
                    GeometryType(geom),
                    ST_SRID(geom),
                    ST_Area(geom::geography) / 1000000.0,
                    ST_XMin(Box2D(geom)),
                    ST_YMin(Box2D(geom)),
                    ST_XMax(Box2D(geom)),
                    ST_YMax(Box2D(geom))
                FROM public.sakarya_boundary
                WHERE boundary_id = 1;
            """)

            boundary = cursor.fetchone()

            if not boundary[0] or boundary[1]:
                raise RuntimeError("Imported Sakarya boundary is invalid or empty.")

            print("\nBoundary validation:")
            print("Valid:", boundary[0])
            print("Empty:", boundary[1])
            print("Geometry:", boundary[2])
            print("SRID:", boundary[3])
            print("Area km2:", round(boundary[4], 2))
            print(
                "Bounds:",
                boundary[5], boundary[6],
                boundary[7], boundary[8]
            )

            cursor.execute("""
                CREATE OR REPLACE VIEW public.sakarya_grid_cell AS
                WITH clipped AS (
                    SELECT
                        g.cell_id,
                        g.geom AS grid_geom,
                        ST_Intersection(g.geom, b.geom) AS clipped_geom,
                        g.forest_frac
                    FROM public.grid_cell g
                    CROSS JOIN public.sakarya_boundary b
                    WHERE b.boundary_id = 1
                      AND ST_Intersects(g.geom, b.geom)
                )
                SELECT
                    cell_id,
                    grid_geom,
                    clipped_geom,
                    forest_frac,
                    ST_Area(clipped_geom::geography) AS area_inside_m2,
                    ST_Area(clipped_geom::geography)
                        / NULLIF(ST_Area(grid_geom::geography), 0)
                        AS boundary_fraction
                FROM clipped
                WHERE ST_Area(clipped_geom::geography) > 1;
            """)

            cursor.execute("""
                SELECT
                    COUNT(*),
                    ROUND(
                        (SUM(area_inside_m2) / 1000000.0)::numeric,
                        2
                    ),
                    COUNT(*) FILTER (
                        WHERE boundary_fraction >= 0.999
                    ),
                    COUNT(*) FILTER (
                        WHERE boundary_fraction < 0.999
                    )
                FROM public.sakarya_grid_cell;
            """)

            grid = cursor.fetchone()

            print("\nSakarya grid summary:")
            print("Intersecting cells:", grid[0])
            print("Covered area km2:", grid[1])
            print("Almost fully inside:", grid[2])
            print("Partially inside:", grid[3])

            if grid[0] == 0:
                raise RuntimeError(
                    "No existing grid cells intersect the Sakarya boundary."
                )

    print("\n====================================")
    print("SAKARYA BOUNDARY IMPORT SUCCESSFUL")
    print("====================================")
    print("Original grid_cell table was preserved.")
    print("New table: sakarya_boundary")
    print("New view: sakarya_grid_cell")


if __name__ == "__main__":
    main()
