BEGIN;

-- Temporary staging table
CREATE TEMP TABLE weather_daily_import
(LIKE public.weather_daily);

-- Load both CSV files into staging
COPY weather_daily_import (
    source,
    lat,
    lon,
    weather_date,
    temp_max_c,
    humidity_mean_pct,
    wind_speed_max_ms,
    wind_direction_dominant_deg,
    precipitation_sum_mm,
    surface_pressure_mean_hpa
)
FROM '/tmp/era5_daily_2024.csv'
WITH (FORMAT CSV, HEADER TRUE);

COPY weather_daily_import (
    source,
    lat,
    lon,
    weather_date,
    temp_max_c,
    humidity_mean_pct,
    wind_speed_max_ms,
    wind_direction_dominant_deg,
    precipitation_sum_mm,
    surface_pressure_mean_hpa
)
FROM '/tmp/era5_daily_2025.csv'
WITH (FORMAT CSV, HEADER TRUE);

-- Validate staged data before inserting
DO $validate$
DECLARE
    r24 BIGINT;
    r25 BIGINT;
    l24 BIGINT;
    l25 BIGINT;
    d24 BIGINT;
    d25 BIGINT;
    first24 DATE;
    first25 DATE;
    last24 DATE;
    last25 DATE;
BEGIN
    IF EXISTS (
        SELECT 1
        FROM weather_daily_import
        WHERE source <> 'era5_daily'
    ) THEN
        RAISE EXCEPTION 'Unexpected source in CSV files';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM weather_daily_import
        GROUP BY source, lat, lon, weather_date
        HAVING COUNT(*) > 1
    ) THEN
        RAISE EXCEPTION 'Duplicate records found in staging data';
    END IF;

    SELECT
        COUNT(*) FILTER (WHERE EXTRACT(YEAR FROM weather_date) = 2024),
        COUNT(DISTINCT (lat, lon))
            FILTER (WHERE EXTRACT(YEAR FROM weather_date) = 2024),
        COUNT(DISTINCT weather_date)
            FILTER (WHERE EXTRACT(YEAR FROM weather_date) = 2024),
        MIN(weather_date)
            FILTER (WHERE EXTRACT(YEAR FROM weather_date) = 2024),
        MAX(weather_date)
            FILTER (WHERE EXTRACT(YEAR FROM weather_date) = 2024),

        COUNT(*) FILTER (WHERE EXTRACT(YEAR FROM weather_date) = 2025),
        COUNT(DISTINCT (lat, lon))
            FILTER (WHERE EXTRACT(YEAR FROM weather_date) = 2025),
        COUNT(DISTINCT weather_date)
            FILTER (WHERE EXTRACT(YEAR FROM weather_date) = 2025),
        MIN(weather_date)
            FILTER (WHERE EXTRACT(YEAR FROM weather_date) = 2025),
        MAX(weather_date)
            FILTER (WHERE EXTRACT(YEAR FROM weather_date) = 2025)
    INTO
        r24, l24, d24, first24, last24,
        r25, l25, d25, first25, last25
    FROM weather_daily_import;

    IF r24 <> 43920 OR l24 <> 120 OR d24 <> 366
       OR first24 <> DATE '2024-01-01'
       OR last24 <> DATE '2024-12-31' THEN
        RAISE EXCEPTION '2024 validation failed';
    END IF;

    IF r25 <> 43800 OR l25 <> 120 OR d25 <> 365
       OR first25 <> DATE '2025-01-01'
       OR last25 <> DATE '2025-12-31' THEN
        RAISE EXCEPTION '2025 validation failed';
    END IF;

    RAISE NOTICE '2024 and 2025 staging validation successful';
END
$validate$;

-- Insert without overwriting existing records
INSERT INTO public.weather_daily (
    source,
    lat,
    lon,
    weather_date,
    temp_max_c,
    humidity_mean_pct,
    wind_speed_max_ms,
    wind_direction_dominant_deg,
    precipitation_sum_mm,
    surface_pressure_mean_hpa
)
SELECT
    source,
    lat,
    lon,
    weather_date,
    temp_max_c,
    humidity_mean_pct,
    wind_speed_max_ms,
    wind_direction_dominant_deg,
    precipitation_sum_mm,
    surface_pressure_mean_hpa
FROM weather_daily_import
ON CONFLICT (source, lat, lon, weather_date)
DO NOTHING;

-- Verify the final database contents before committing
DO $final_check$
DECLARE
    r24 BIGINT;
    r25 BIGINT;
    old_records BIGINT;
    total_records BIGINT;
BEGIN
    SELECT COUNT(*) INTO r24
    FROM public.weather_daily
    WHERE source = 'era5_daily'
      AND weather_date >= DATE '2024-01-01'
      AND weather_date < DATE '2025-01-01';

    SELECT COUNT(*) INTO r25
    FROM public.weather_daily
    WHERE source = 'era5_daily'
      AND weather_date >= DATE '2025-01-01'
      AND weather_date < DATE '2026-01-01';

    SELECT COUNT(*) INTO old_records
    FROM public.weather_daily
    WHERE source = 'era5_daily'
      AND weather_date < DATE '2024-01-01';

    SELECT COUNT(*) INTO total_records
    FROM public.weather_daily
    WHERE source = 'era5_daily';

    IF r24 <> 43920 OR r25 <> 43800 THEN
        RAISE EXCEPTION 'Final 2024/2025 record count validation failed';
    END IF;

    IF old_records <> 131400 THEN
        RAISE EXCEPTION 'Existing 2021-2023 data count changed unexpectedly';
    END IF;

    IF total_records <> 219120 THEN
        RAISE EXCEPTION 'Unexpected final record count: %', total_records;
    END IF;

    RAISE NOTICE 'FINAL VALIDATION SUCCESSFUL';
END
$final_check$;

COMMIT;