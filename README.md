# AI-FFD: AI-Based Forest Fire Risk Prediction and Early Warning System

**Yapay Zekâ Destekli Orman Yangını Tahmin ve Erken Uyarı Sistemi**  
*BSM 401 – Computer Engineering Design Project | Sakarya University (2026–2027 Fall)*

---

## Overview

**AI-FFD** is a proactive, data-driven forest fire risk prediction and early warning system designed to estimate **next-day fire risk probability** on a standardized **1 km × 1 km** spatial grid. Rather than relying solely on reactive flame/smoke detection, AI-FFD fuses meteorological, multispectral satellite, topographic, and historical thermal anomaly data to support crew pre-positioning and patrol prioritization.

> **Note:** This repository contains the architectural documentation, UML/ER diagrams, and the initial **Google Colab prototype scripts** developed during the BSM 401 design phase.

---

## System Architecture & Data Sources

AI-FFD follows a modular 4-layer architecture (**Data Ingestion → ETL & Spatiotemporal Alignment → AI Engine → Presentation & Alerting**) targeting an AWS cloud deployment (S3, RDS PostgreSQL/PostGIS, EC2, FastAPI).

| Category | Source | Native Resolution | Role in System |
| :--- | :--- | :--- | :--- |
| **Historical Weather (Training)** | Copernicus ERA5-Land | ~11 km (0.1° × 0.1°) | Historical reanalysis meteorological features |
| **Operational Weather (Inference)** | ECMWF IFS HRES (Open-Meteo API) | 9 km (6-hour updates) | Zero-latency forecast features for live risk scoring |
| **Vegetation & Moisture** | ESA Sentinel-2 | 10 m (5-day cycle) | Cloud-masked NDVI and NDMI indices |
| **Topography** | USGS SRTM DEM | 30 m (Static) | Elevation, Slope, and Aspect |
| **Fire Labels (Ground Truth)** | NASA FIRMS (MODIS / VIIRS) | 1 km / 375 m | Historical thermal anomalies (FRP & binary target) |

---

## Prototype Results (Google Colab)

To validate the tabular modeling pipeline, a prototype experiment was conducted using **51 engineered features** (7-day lookback statistics of 11 dynamic variables + 8 static features) with a strict **chronological split** (`2006–2020` Train, `2021` Validation, `2022` Test) and a 7-day buffer between splits to prevent data leakage. Class imbalance was handled via class weighting (`scale_pos_weight` / `class_weight`) and AUPRC-based threshold optimization.

| Metric | XGBoost | Random Forest |
| :--- | :---: | :---: |
| **Accuracy** | 78.00% | 75.21% |
| **Precision** | 62.79% | 59.16% |
| **Recall** | **84.12%** | 83.81% |
| **F1-Score** | **0.719** | 0.694 |
| **False Alarm Rate** | **25.08%** | 29.11% |
| **Test Samples (2022)** | 1,900 (636 Fire / 1,264 No-Fire) | 1,900 (636 Fire / 1,264 No-Fire) |

*Disclaimer: Negative samples in this prototype were subsampled; under real-world fire frequencies, precision is expected to be lower while recall remains the primary optimization target.*

---

## Repository Structure

```text
ai-ffd/
├── prototype/
│   ├── XGBoost.py          # XGBoost training, AUPRC tuning, and evaluation
│   └── RandomForest.py     # Random Forest baseline training and evaluation
├── docs/
│   └── diagrams/           # ER, UML Use Case, UML Sequence, and Cloud Architecture diagrams
├── requirements.txt        # Python dependencies for prototype scripts
├── .gitignore
└── README.md
