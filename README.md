# RescueOP ML API — River Discharge Prediction

FastAPI service that serves the machine-learning model from `notebooks/RescueOP.ipynb`
and logs every prediction to **Supabase**. It is deployed on **Vercel** (FastAPI preset,
single serverless function) and is consumed by the
[RiverDrift 3D Earth](https://riverdrift-3d-earth.vercel.app) flood missing-person predictor.

```
Browser (RiverDrift page) ──► Vercel FastAPI function (/api/predict)
                                   │  1. loads model/flow_model.pkl + metadata.json
                                   │  2. HistGradientBoostingRegressor inference
                                   ▼
                              Supabase PostgREST ──► public.ml_discharge_predictions
```

## What the model does

| | |
|---|---|
| **Algorithm** | `HistGradientBoostingRegressor` (`max_iter=200`, `learning_rate=0.05`, `max_depth=10`, `random_state=42`) inside a `OneHotEncoder` + `SimpleImputer` + `ColumnTransformer` pipeline |
| **Target** | `Total_discharge (m3/sec)` |
| **Inputs** | `Station` (one-hot, 16 known stations), `Latitude`, `Longitude`, `River Water Level (m)`, `Area (m2)`, `Velocity (m/sec)`, `hour`, `month`, `dayofyear` |
| **Training data** | [River Velocity & Discharge (Telemetry - Hourly), Delhi SW GW 2021-2025](https://nwdp.nwic.gov.in/dataset/river-velocity-discharge-telemetry-hourly-delhi-sw-gw) — 2,198,237 raw rows → 2,190,414 after the notebook's cleaning rules |
| **Split** | chronological 80 / 20 (1,752,331 train / 438,083 test) |
| **Test metrics** | MAE **0.4393**, RMSE **0.7688**, R² **0.9936** (notebook: 0.4498 / 0.7709 / 0.9935 — the portal CSV was refreshed after the notebook run) |
| **Model version** | `rescueop-hgb-2026.12.29` |
| **Artifact** | `model/flow_model.pkl` (~0.32 MB, joblib) + `model/metadata.json` |

### Two things to know about the data

1. **Coordinate columns are swapped in the source CSV.** In the raw dataset the column
   named `Latitude` contains geographic longitude (~77.2°E, Delhi) and `Longitude`
   contains geographic latitude (~28.6°N). The model is trained on the raw columns exactly
   as the notebook does. The API accepts **standard geographic `latitude`/`longitude`**,
   swaps them back into the model's raw feature order at inference, and reports the true
   coordinates in `GET /api/stations`. The `features` object in a prediction response shows
   the raw model features (so `features.Latitude` is the geographic longitude).
2. **Scope.** The model is trained only on 16 Delhi drain/river telemetry stations. For
   stations outside that list the encoder ignores the station identity and predicts from
   water level, area, velocity, coordinates and time. The response flags this with
   `station_known: false` and suggests the `nearest_station`. Treat out-of-Delhi inputs
   as an indicative estimate, not a calibrated forecast.

## API reference

Base URL (production): `https://rescueop-ml-api.vercel.app`
Interactive docs: `/api/docs` · OpenAPI: `/api/openapi.json`

| Method | Path | Description |
|---|---|---|
| `GET` | `/` or `/api` | Service info and endpoint index |
| `GET` | `/api/health` | Model loaded, model version, Supabase reachability |
| `GET` | `/api/model/info` | Metrics, feature schema, station catalogue, training info, environment |
| `GET` | `/api/stations` | The 16 known stations with true geographic coordinates |
| `POST` | `/api/predict` | Predict discharge for one observation and log it to Supabase |
| `POST` | `/api/predict/batch` | Predict 1–100 observations in one call |
| `GET` | `/api/predictions?limit=20&station=...` | Most recent logged predictions from Supabase |

### Example

```bash
curl -X POST https://rescueop-ml-api.vercel.app/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "station": "Mall Road Bridge",
    "latitude": 28.698,
    "longitude": 77.209,
    "water_level_m": 2.1,
    "area_m2": 52.4,
    "velocity_mps": 0.86,
    "timestamp": "2026-07-15T09:00:00+05:30",
    "client_id": "riverdrift-web"
  }'
```

```json
{
  "id": "4d5820bc-7c69-40c9-9c0f-35371c9f7da0",
  "created_at": "2026-12-29T17:28:54.516204Z",
  "station": "Mall Road Bridge",
  "station_known": true,
  "nearest_station": null,
  "nearest_station_distance_km": null,
  "predicted_discharge_m3s": 27.8263,
  "raw_model_output_m3s": 27.8263,
  "physics_discharge_m3s": 45.064,
  "model_version": "rescueop-hgb-2026.12.29",
  "feature_timestamp": "2026-07-15T09:00:00+05:30",
  "features": {
    "Latitude": 77.209,
    "Longitude": 28.698,
    "River Water Level (m)": 2.1,
    "Area (m2)": 52.4,
    "Velocity (m/sec)": 0.86,
    "hour": 9,
    "month": 7,
    "dayofyear": 196
  },
  "persisted": true
}
```

Field notes:

- `timestamp` is optional (defaults to now). Timezone-aware values are converted to IST
  (`Asia/Kolkata`) to match the training timestamps; naive values are treated as IST.
- `station` lookup is case-insensitive. Unknown names are allowed.
- `predicted_discharge_m3s` is clamped at 0; `raw_model_output_m3s` is the unclamped regressor output.
- `physics_discharge_m3s` is the reference `Q = area × velocity`.
- `persisted: true` means the prediction row was written to Supabase. A Supabase outage never
  fails a prediction — the response simply has `persisted: false` and the error is logged.

## Repository layout

```
main.py                     Vercel FastAPI entrypoint (exports app)
rescueop/
  main.py                   FastAPI routes, CORS, orchestration
  model.py                  ModelService: load artifact, resolve station, predict
  predictor.py              Shared numpy/sklearn serving logic (no pandas)
  db.py                     Supabase PostgREST client (insert / recent / health)
  schemas.py                Pydantic request/response models
  config.py                 Environment configuration
model/
  flow_model.pkl            Serving artifact (fitted encoder + imputer + regressor)
  metadata.json             Metrics, schema, stations, training provenance
train.py                    Reproducible training script (port of the notebook)
notebooks/RescueOP.ipynb    Original notebook
supabase/migrations/        SQL migration for the prediction log table
tests/test_api.py           Hermetic API tests (no network)
requirements.txt            Pinned runtime dependencies (Python 3.12)
vercel.json                 Function config (includes model/**)
```

## Driving the RiverDrift simulation

The [RiverDrift page](https://riverdrift-3d-earth.vercel.app) calls this API from its
**River Discharge ML → Drives Simulation** modal. A prediction is attached to the target
pin (per-pin, so several pins can each keep their own ML drive) and changes how the
terrain-locked particle simulation behaves for that pin:

| Simulation input | Formula | Clamp |
|---|---|---|
| Drift speed | `predicted_discharge_m3s / area_m2` (continuity) | 0.15–8 m/s |
| Flood-stage ceiling | `base_stage_m × (predicted_discharge_m3s / q50)^0.35` | 3–25 m |

`q50` is the median training discharge read from `target_distribution.p50` in
`GET /api/model/info` (7.81 m³/s for `rescueop-hgb-2026.12.29`), with 7.81 as the
frontend fallback. On prediction the pin moves to the station coordinates, the flow
direction is re-detected, and the simulation re-runs. Moving the **Flood Rise (base)**
slider rescales the active ML flood ceilings; manually moving a pin, jumping to a preset,
or pressing **Clear** removes the ML drive for that pin and restores the default hydraulics.

## Supabase connection

Project: `https://neuwcnnfbwhqonmmybhk.supabase.co`
Table: `public.ml_discharge_predictions` (migration in `supabase/migrations/`).

Each row stores the inputs, derived time features, prediction, physics reference,
`model_version`, `latency_ms`, optional `client_id` and `created_at`.

Security model:

- RLS is enabled. `anon` / `authenticated` are granted **only `SELECT` and `INSERT`**;
  updates and deletes are denied.
- The Vercel function authenticates with the **publishable key** (`SUPABASE_PUBLISHABLE_KEY`),
  which is safe to use server-side under those policies. If a secret/service-role key is
  configured (`SUPABASE_SECRET_KEY` or `SUPABASE_SERVICE_ROLE_KEY`), it takes precedence.
- Because reads are open to holders of the publishable key, do not put personal data in
  `client_id` or other log columns.

Vercel environment variables (production, preview, development):

| Variable | Example |
|---|---|
| `SUPABASE_URL` | `https://neuwcnnfbwhqonmmybhk.supabase.co` |
| `SUPABASE_PUBLISHABLE_KEY` | `sb_publishable_...` |
| `ALLOWED_ORIGINS` *(optional)* | `*` or `https://riverdrift-3d-earth.vercel.app` |

## Local development

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (source .venv/bin/activate on Unix)
pip install -r requirements.txt uvicorn pytest
copy .env.example .env            # fill in Supabase values, then load them into your shell

uvicorn main:app --reload --port 8000
# open http://127.0.0.1:8000/api/docs
```

Tests (they stub out Supabase, so nothing is written):

```bash
python -m unittest discover -s tests -v
```

## Retraining / making model changes

The notebook (`notebooks/RescueOP.ipynb`) remains the experimentation space. When you are
ready to ship a change:

1. **Option A — update the training script (recommended for repeatable changes).** Edit
   `load_and_clean`, `derive_time_features`, `build_pipeline` or `HGB_PARAMS` in `train.py`
   to mirror your notebook changes. If you add/remove features, update `ROW_FEATURES` and
   `artifact_predict` in `rescueop/predictor.py` and the request/response mapping in
   `rescueop/model.py` / `rescueop/schemas.py` too.
2. **Option B — train in Colab**, then convert the notebook `Pipeline` to the serving
   artifact:

   ```python
   import joblib
   from rescueop.predictor import build_serving_artifact
   artifact = build_serving_artifact(model, stations)   # stations: list of station names
   joblib.dump(artifact, "model/flow_model.pkl", compress=3)
   ```

3. **Download the dataset** (331 MB, not committed — see `.gitignore`):

   ```bash
   curl -L -o data/river_velocity_discharge_tele_hr_delhi_sw_gw_dl_2021_2025.csv \
     "https://nwdp.nwic.gov.in/dataset/494eb528-6d54-4ec0-acf5-0a365a3579ad/resource/562617eb-9c61-444f-a4a2-1ffee41c46a8/download/river_velocity_discharge_tele_hr_delhi_sw_gw_dl_2021_2025.csv"
   ```

4. **Run training** — it reproduces the notebook cleaning/split/pipeline, prints MAE/RMSE/R²,
   verifies that the serving artifact matches the pipeline exactly, and rewrites
   `model/flow_model.pkl` + `model/metadata.json`.

   ```bash
   python train.py --data data/river_velocity_discharge_tele_hr_delhi_sw_gw_dl_2021_2025.csv \
                   --version rescueop-hgb-2027.01.15
   ```

   Keep `requirements.txt` pins aligned with the environment that produced the artifact
   (recorded in `model/metadata.json -> environment`); scikit-learn pickles are version-sensitive.

5. **Test locally**, then commit and push to `main`. Vercel auto-deploys the new model with
   no dashboard changes:

   ```bash
   python -m unittest discover -s tests -v
   git add model/ train.py rescueop/ tests/ && git commit -m "model: retrain v2027.01.15" && git push
   ```

The deployed `/api/health` and `/api/model/info` immediately report the new `model_version`.

## Deployment notes

- Vercel detects FastAPI from `requirements.txt` and loads `app` from `main.py` (zero-config
  preset). `vercel.json` only configures the function: `includeFiles: model/**` so the
  artifact ships with the bundle, and exclusions for tests/notebooks/data.
- Python is pinned to 3.12 via `.python-version`.
- Serving does not import pandas; the artifact is a dictionary of fitted sklearn estimators
  consumed through `rescueop/predictor.py`, keeping the serverless bundle small and the cold
  start short.
