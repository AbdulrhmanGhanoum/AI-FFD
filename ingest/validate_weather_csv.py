import csv
from pathlib import Path
from collections import defaultdict

folder = Path("data/weather_downloads")

for year in [2024, 2025]:

    file = folder / f"era5_daily_{year}.csv"

    print("\n" + "=" * 45)
    print(f"VALIDATING {year}")
    print("=" * 45)

    locations = defaultdict(set)
    total = 0
    duplicates = 0
    seen = set()
    invalid = 0

    with file.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            total += 1

            try:
                lat = float(row["lat"])
                lon = float(row["lon"])
                day = row["weather_date"]

                key = (lat, lon, day)

                if key in seen:
                    duplicates += 1

                seen.add(key)
                locations[(lat, lon)].add(day)

            except Exception:
                invalid += 1

    expected_days = 366 if year == 2024 else 365

    incomplete = [
        (location, len(days))
        for location, days in locations.items()
        if len(days) != expected_days
    ]

    print("Total records:", total)
    print("Unique locations:", len(locations))
    print("Expected records:", 120 * expected_days)
    print("Duplicate records:", duplicates)
    print("Invalid records:", invalid)
    print("Incomplete locations:", len(incomplete))

    if incomplete:
        print("Examples:", incomplete[:5])

    if (
        total == 120 * expected_days
        and len(locations) == 120
        and duplicates == 0
        and invalid == 0
        and not incomplete
    ):
        print("RESULT: COMPLETE")
    else:
        print("RESULT: NEEDS INVESTIGATION")

