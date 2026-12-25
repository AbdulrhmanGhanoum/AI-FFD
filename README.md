# AI-FFD: forest fire risk prototype for Sakarya

A university design project (BSM 401, Sakarya University). For each 1 km forest cell, an XGBoost model ranks the risk of a satellite fire detection on the **next day**.

**This is a prototype, not an early-warning system.** The colours are relative ranks, not probabilities, and most highlighted cells will have no fire.

## Data

| Source                                      | Use                                 |
| ------------------------------------------- | ----------------------------------- |
| NASA FIRMS VIIRS (Suomi-NPP, NOAA-20)       | fire labels and recent-fire feature |
| ERA5 daily, through Open-Meteo (120 points) | training weather                    |
| ECMWF IFS, through Open-Meteo               | experimental live forecast          |
| ESA WorldCover 2021                         | forest and built-up shares          |
| geoBoundaries                               | province borders                    |

Data files are not part of the repository.

A label is positive when a detection falls on tree cover, has nominal or high confidence and, where the file has a `type` column, is type 0.

## Results

Each year is tested by a model trained only on earlier years. Numbers are fire cell-days caught among the highest-ranked 10% of cells each day.

|                        | 2023  | 2024  | 2025    | 2026  |
| ---------------------- | ----- | ----- | ------- | ----- |
| XGBoost                | 8/25  | 10/23 | 38/138  | 7/10  |
| Past fire history only | 3/25  | 4/23  | not run | 2/10  |
| Season and temperature | 2/25  | 2/23  | not run | 1/10  |
| ROC-AUC (XGBoost)      | 0.730 | 0.824 | 0.661   | 0.885 |

2026 covers 1 January to 18 December, and its latest labels are provisional.

## Requirements

Windows, Docker Desktop, Python 3.13. An NVIDIA GPU is needed for training as written (`device="cuda"`).

```powershell
py -m venv .venv-restore
.\.venv-restore\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-restore\Scripts\python.exe -m pip install psycopg2-binary fastapi uvicorn requests pandas numpy pyarrow xgboost scikit-learn rasterio pyproj matplotlib
```

## Database

The scripts expect PostgreSQL 16 with PostGIS 3.4, database `aiffd_restore` on `localhost:5433`, in the container `aiffd-db-restore`.

```powershell
docker start aiffd-db-restore
```

The project was built by restoring a database dump. That dump is not in the repository, so a fresh clone cannot reproduce the database with these steps alone.

## Run the map

```powershell
.\.venv-restore\Scripts\python.exe -m uvicorn app.main:app
```

Open http://127.0.0.1:8000. You can browse dates from 2023 to 18 December 2026 and any saved live forecast. It needs the training tables and model files described below.

## Live forecast (experimental)

Get a free FIRMS map key and keep it out of the repository.

```powershell
$env:FIRMS_MAP_KEY = "your-key"
.\.venv-restore\Scripts\python.exe .\ingest\live_predict.py
```

Without a key, recent fires are set to zero. `pipeline\run_daily.ps1` runs the forecast and writes `logs\daily.log`; schedule it with Windows Task Scheduler. It does not retrain the model.

## Rebuild the model

Run in this order, from the project folder, with `python` meaning `.\.venv-restore\Scripts\python.exe`.

| Step | Script                        | Result                                          |
| ---- | ----------------------------- | ----------------------------------------------- |
| 1    | `ingest\load_all_viirs.py`    | fire detections, 2021-2025                      |
| 2    | `ingest\build_training.py`    | `training_era5.parquet`                         |
| 3    | `ingest\train_xgboost.py`     | `xgb_test2023/2024/2025.json`                   |
| 4    | `ingest\compare_baselines.py` | baselines for 2023-2024                         |
| 5    | `ingest\live_predict.py`      | creates `xgb_final.json` (2021-2025) if missing |
| 6    | `ingest\train_2026.py`        | 2026 test and `xgb_2026.json`                   |
| 7    | `ingest\report_data.py`       | tables and figures in `report_output\`          |

Step 6 needs `data\weather_downloads\era5_sakarya_2026.csv` and the 2026 FIRMS files in `data\firms\`.

The map and live forecast use the test-year models and `xgb_final.json`, not `xgb_2026.json`.

## Seven-province expansion (in progress)

Scripts in `pipeline\` read `config.toml`: `build_grid.py`, `build_landcover.py`, `load_fires.py`.

The grid (34,845 cells), land cover and fire counts are done for Sakarya, Kocaeli, Yalova, Bursa, Bilecik, Bolu and Düzce. Weather download and training for this region are not done.

## Limitations

- Very few fire examples, and results vary a lot between years.
- The ECMWF bias correction comes from one summer and is unverified in winter.
