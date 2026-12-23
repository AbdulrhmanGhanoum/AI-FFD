CREATE EXTENSION IF NOT EXISTS postgis;
CREATE TABLE grid_cell (cell_id serial PRIMARY KEY, geom geometry(Polygon,4326));
CREATE TABLE risk_prediction (cell_id int REFERENCES grid_cell, target_date date, risk_prob real,
  PRIMARY KEY (cell_id, target_date));
CREATE TABLE weather_hourly (source text, lat real, lon real, time timestamp,
  temp_c real, humidity real, wind_speed real, wind_dir real, precip_mm real, pressure_hpa real,
  PRIMARY KEY (source, lat, lon, time));
-- 1 km cells around Sakarya
INSERT INTO grid_cell (geom) SELECT ST_Transform(g.geom, 4326)
FROM ST_SquareGrid(1000, ST_Transform(ST_MakeEnvelope(29.9,40.3,31.0,41.2,4326),32636)) g;
-- FAKE risk values so the map has something to show
INSERT INTO risk_prediction SELECT cell_id, CURRENT_DATE, random() FROM grid_cell;
