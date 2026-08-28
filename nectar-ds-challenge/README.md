# Nectar Data Scientist Challenge — Submission

## Overview
This repository implements all 5 tasks of the Nectar Intelligent Facilities Platform
challenge: EDA, predictive maintenance, energy forecasting, anomaly detection, and
multi-asset connectivity analysis.

## ⚠️ Key Assumption: Synthetic Data
**No real datasets were provided with the challenge — only table schemas.** All data in
`data/raw/` was generated synthetically via `data/generate_synthetic_data.py`, designed to
realistically match the specified schema and to exhibit properties a real facilities dataset
would have:
- 3 sites × 2 buildings × ~8 assets (chillers, pumps, AHUs, sensors, meters) = 49 assets
- 90 days of hourly telemetry (~103K rows)
- Daily/weekly seasonality in power consumption and occupancy
- Faults preceded by a realistic 18-hour degradation window (rising vibration/temp/power)
  rather than random spikes, so predictive maintenance has genuine learnable signal
- ~2% missing values (MCAR) across sensor columns
- Deliberately injected data-quality issues: 1 orphan asset, 1 duplicate connection
- A handful of anomalies independent of faults, to validate unsupervised anomaly detection

This is documented explicitly so the modeling results are understood as a **proof of
methodology**, not real operational findings. The same pipeline runs unchanged against real
telemetry once available — only the ingestion path (`data/raw/*.csv`) would need to point at
the real export.

## Setup
```bash
pip install -r requirements.txt
python3 data/generate_synthetic_data.py   # generates data/raw/*.csv
python3 src/eda.py                        # Task 1
python3 src/predictive_maintenance.py     # Task 2
python3 src/energy_forecasting.py         # Task 3
python3 src/anomaly_detection.py          # Task 4
python3 src/asset_connectivity.py         # Task 5
```
All figures are written to `outputs/figures/`, trained models to `outputs/model_artifacts/`.

**Note on notebooks vs scripts**: each task is implemented as a standalone, reproducible
`.py` script in `src/` rather than a Jupyter notebook. This was a deliberate choice for
code quality/reproducibility (scripts are diffable, testable, and re-run deterministically
top-to-bottom, unlike notebooks with out-of-order cell execution). Each script's console
output doubles as the analysis narrative. Happy to convert any script to a notebook on
request.

## Architecture / Repo Structure
```
data/
  generate_synthetic_data.py   # synthetic data generator (documented assumptions above)
  raw/                         # sensor_telemetry.csv, asset_metadata.csv, asset_connectivity.csv
src/
  eda.py                       # Task 1
  predictive_maintenance.py    # Task 2 - XGBoost classifier
  energy_forecasting.py        # Task 3 - XGBoost regressor
  anomaly_detection.py         # Task 4 - Isolation Forest + statistical z-score
  asset_connectivity.py        # Task 5 - networkx graph analysis
outputs/
  figures/                     # all generated plots
  model_artifacts/             # pickled trained models
  high_confidence_anomalies.csv
api/                            # bonus: FastAPI deployment of the failure model
reports/                        # final summary deck/report
```

## Task-by-Task Summary & Results

### Task 1 — EDA
Key findings from the synthetic data (see `outputs/figures/01-06`):
- Power consumption peaks around 15:00 on weekdays, tracking occupancy; weekday average
  (~25 kWh) roughly double weekend average (~14 kWh).
- Vibration is the strongest single correlate of `fault_flag` in the correlation matrix.
- Pre-fault window analysis shows a clear ~18-hour ramp in vibration, temperature, and power
  before a fault fires — the basis for the Task 2 feature engineering.

### Task 2 — Predictive Maintenance (XGBoost)
- **Label**: 1 if the asset fails within the next 24 hours, 0 otherwise (forward-looking
  window; rows during an active fault are excluded from training).
- **Features**: rolling mean/std (6h/12h/24h) of temperature/vibration/power, rate-of-change,
  asset type, capacity, asset age, time-of-day/day-of-week.
- **Split**: time-based (train on first 70% of the 90-day window, test on the last 30%) to
  avoid leakage — never randomly shuffled, since telemetry is time-series.
- **Why XGBoost**: handles severe class imbalance well via `scale_pos_weight`, requires no
  feature scaling, and gives interpretable feature importances — a good fit for a rare-event
  tabular problem with mixed feature types.
- **Results**: Precision 0.49, Recall 0.65, F1 0.55, **ROC-AUC 0.90**.
- **Top features**: rolling vibration std (12h/24h) dominates, followed by raw vibration and
  operating mode — consistent with how faults were constructed, and directionally what a
  facilities engineer would expect (rising vibration variance is a classic early-warning sign
  before mechanical failure).
- **Business impact**: at 65% recall, roughly 2 in 3 failures could be caught a day in
  advance, allowing scheduled rather than emergency maintenance. The precision/recall
  trade-off (threshold) should be tuned with the ops team — false positives cost a wasted
  inspection, false negatives cost unplanned downtime, and those costs aren't symmetric.

### Task 3 — Energy Consumption Forecasting (XGBoost regressor)
- **Approach**: aggregate telemetry to building-hourly totals; one shared XGBoost model
  across all buildings (building_id one-hot encoded) rather than per-building models — lets
  the model share seasonal patterns while still learning building-level offsets.
- **Features**: lag features (1h, 2h, 3h, 24h, 48h, **168h/1-week**), rolling means, hour,
  day-of-week, weekend flag.
- **Results**: MAE 11.6 kWh, RMSE 17.3 kWh, **MAPE 8.1%**.
- **Top feature**: the 1-week-ago lag dominates importance — expected, since our synthetic
  data has strong weekly seasonality (weekday/weekend cycle repeats).
- **Business impact**: ~8% forecast error on next-day load supports proactive demand
  shifting / peak-shaving decisions; tightening this further would likely need weather data,
  which wasn't in scope of the provided schema.

### Task 4 — Anomaly Detection (Isolation Forest + statistical thresholding)
- Two independent, complementary methods: (1) Isolation Forest on multivariate sensor
  features (catches contextual anomalies), (2) rolling z-score per asset (interpretable,
  catches univariate spikes). Points flagged by **both** are treated as high-confidence.
- **Validation**: 100% of the known synthetic fault events were also flagged by the
  Isolation Forest — a useful sanity check even though the model never saw `fault_flag`
  during training.
- Output: `outputs/high_confidence_anomalies.csv` — a ranked, reviewable list rather than a
  black-box binary flag, so operations teams can triage instead of chasing every alert.

### Task 5 — Asset Connectivity Analysis (networkx)
- Directed graph built from both the metadata hierarchy (`parent_asset_id`) and explicit
  `asset_connectivity.csv` edges.
- **Data quality issues found** (deliberately injected to test the pipeline, but the checks
  themselves are general-purpose): 1 orphan/isolated asset, 1 duplicate connection, 0 invalid
  parent references in this run.
- **Failure propagation example**: simulating a chiller failure shows 7 downstream assets
  affected (2 AHUs, their environmental sensors, the associated pump and its flow
  sensor/energy meter) — i.e., a single chiller failure can silently degrade monitoring
  coverage for an entire building wing, not just cooling.
- Example graph queries (see script output): assets connected to a given chiller, all assets
  under a site, downstream impact of any asset failing.

## Design Decisions & Trade-offs
- **Time-based splits everywhere** (not random k-fold) — telemetry is sequential, and
  random splits would leak future information into training.
- **XGBoost over deep learning** (LSTM/TFT) for forecasting — the 90-day synthetic dataset is
  too small to justify a deep model, and gradient-boosted trees are easier to explain to a
  facilities/ops audience, which the challenge explicitly values ("focus on explainability").
- **Two-method anomaly detection** rather than one — an interpretable statistical baseline
  guards against blindly trusting a black-box Isolation Forest score.
- **One shared model per task** (not one model per asset/building) — pools data across a
  small number of entities, more robust than fragmenting an already-limited dataset.

## Bonus
Two bonus deliverables are included:

1. **Interactive dashboard** — `dashboard/app.py` (Streamlit). Run from the project root:
   ```bash
   streamlit run dashboard/app.py
   ```
   Then open the local URL it prints (usually http://localhost:8501). Covers: site overview,
   asset health status table, a live failure-prediction simulator (pick any asset and see the
   model's real-time 24h failure probability), energy trend explorer per building, anomaly
   alert timeline, and an interactive asset connectivity/failure-propagation graph.

2. **Model deployment API** — `api/main.py` (FastAPI). Run from the project root:
   ```bash
   uvicorn api.main:app --reload
   ```
   Then POST asset telemetry to `http://localhost:8000/predict_failure` to get a failure
   probability. Requires `outputs/model_artifacts/predictive_maintenance_xgb.pkl` to exist
   (run `python src/predictive_maintenance.py` first if you haven't).

## Reproducibility
All randomness is seeded (`np.random.default_rng(42)`, `random_state=42` throughout).
Re-running the pipeline end-to-end produces identical results.
