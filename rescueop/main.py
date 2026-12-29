"""FastAPI application for the RescueOP river-discharge model.

Deployed on Vercel as a single Python serverless function (``api/index.py``).
"""

from __future__ import annotations

import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .config import settings
from .db import PredictionStore, log_error
from .model import ModelService, utcnow
from .schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    PredictionLogResponse,
    PredictionResponse,
    PredictRequest,
    StationsResponse,
)

service = ModelService()
service.load()

store = PredictionStore(
    url=settings.supabase_url,
    key=settings.supabase_key,
    table=settings.supabase_table,
    timeout_s=settings.http_timeout_s,
    key_kind=settings.supabase_key_kind,
)

DESCRIPTION = """
River discharge prediction API for the **RiverDrift 3D Earth** flood missing-person predictor.

The model is a `HistGradientBoostingRegressor` (scikit-learn 1.6.1) trained on hourly
Delhi SW GW telemetry (2021-2025) to predict `Total_discharge (m3/sec)` from station,
location, water level, cross-section area, velocity and calendar time.

Every successful prediction is appended to the `ml_discharge_predictions` table in Supabase.
""".strip()

app = FastAPI(
    title="RescueOP ML API",
    version=service.model_version if service.loaded else __version__,
    description=DESCRIPTION,
    docs_url="/api/docs",
    redoc_url=None,
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.allowed_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------- helpers
def _require_model() -> None:
    if not service.loaded:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "model_unavailable",
                "message": "The discharge model artifact is not loaded on this deployment.",
            },
        )


def _record_from_result(req: PredictRequest, res: dict[str, Any], latency_ms: float) -> dict[str, Any]:
    features = res["features"]
    return {
        "id": res["id"],
        "station": res["station"],
        "station_known": res["station_known"],
        "latitude": req.latitude,
        "longitude": req.longitude,
        "water_level_m": req.water_level_m,
        "area_m2": req.area_m2,
        "velocity_mps": req.velocity_mps,
        "observed_at": res["feature_timestamp"].isoformat(),
        "feature_hour": int(features["hour"]),
        "feature_month": int(features["month"]),
        "feature_dayofyear": int(features["dayofyear"]),
        "predicted_discharge_m3s": res["predicted_discharge_m3s"],
        "physics_discharge_m3s": res["physics_discharge_m3s"],
        "model_version": res["model_version"],
        "model_name": service.model_name,
        "latency_ms": latency_ms,
        "client_id": req.client_id,
        "inputs": req.model_dump(mode="json", exclude={"client_id"}),
    }


def _response_from_result(res: dict[str, Any], created_at: Any, persisted: bool) -> PredictionResponse:
    return PredictionResponse(**res, created_at=created_at, persisted=persisted)


# ---------------------------------------------------------------------- routes
@app.get("/", include_in_schema=False)
@app.get("/api", include_in_schema=False)
async def root() -> dict[str, Any]:
    return {
        "service": "RescueOP ML API",
        "version": __version__,
        "model_loaded": service.loaded,
        "model_version": service.model_version if service.loaded else None,
        "docs": "/api/docs",
        "openapi": "/api/openapi.json",
        "endpoints": {
            "health": "GET /api/health",
            "model_info": "GET /api/model/info",
            "stations": "GET /api/stations",
            "predict": "POST /api/predict",
            "predict_batch": "POST /api/predict/batch",
            "predictions_log": "GET /api/predictions",
        },
    }


@app.get("/api/health", tags=["system"])
async def health() -> dict[str, Any]:
    db_ok, db_err = await store.check()
    if not service.loaded:
        status = "unavailable"
    elif db_ok:
        status = "ok"
    else:
        status = "degraded"
    return {
        "status": status,
        "model_loaded": service.loaded,
        "model_version": service.model_version if service.loaded else None,
        "supabase_configured": store.configured,
        "supabase_reachable": db_ok,
        "supabase_key_kind": store.key_kind,
        "supabase_table": store.table,
        "supabase_error": db_err,
        "timestamp": utcnow(),
    }


@app.get("/api/model/info", tags=["system"])
async def model_info() -> dict[str, Any]:
    return service.info()


@app.get("/api/stations", response_model=StationsResponse, tags=["model"])
async def stations() -> StationsResponse:
    _require_model()
    items = service.stations()
    return StationsResponse(model_version=service.model_version, count=len(items), stations=items)


@app.post("/api/predict", response_model=PredictionResponse, tags=["predictions"])
async def predict(payload: PredictRequest) -> PredictionResponse:
    _require_model()
    started = time.perf_counter()
    try:
        result = service.predict([payload])[0]
    except HTTPException:
        raise
    except Exception as exc:
        log_error(f"inference failed: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=500, detail="Model inference failed.") from None
    latency_ms = round((time.perf_counter() - started) * 1000, 3)

    record = _record_from_result(payload, result, latency_ms)
    rows, err = await store.insert([record])
    if err:
        log_error(err)
    stored = rows.get(result["id"])
    created_at = stored.get("created_at") if stored else utcnow()
    return _response_from_result(result, created_at, persisted=stored is not None)


@app.post("/api/predict/batch", response_model=BatchPredictResponse, tags=["predictions"])
async def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
    _require_model()
    started = time.perf_counter()
    try:
        results = service.predict(payload.items)
    except Exception as exc:
        log_error(f"batch inference failed: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=500, detail="Model inference failed.") from None
    total_ms = (time.perf_counter() - started) * 1000
    per_item_ms = round(total_ms / max(1, len(results)), 3)

    records = [_record_from_result(req, res, per_item_ms) for req, res in zip(payload.items, results)]
    rows, err = await store.insert(records)
    if err:
        log_error(err)
    now = utcnow()
    responses = []
    for res in results:
        stored = rows.get(res["id"])
        created_at = stored.get("created_at") if stored else now
        responses.append(_response_from_result(res, created_at, persisted=stored is not None))
    return BatchPredictResponse(
        count=len(responses),
        persisted_count=sum(1 for r in responses if r.persisted),
        model_version=service.model_version,
        predictions=responses,
    )


@app.get("/api/predictions", response_model=PredictionLogResponse, tags=["predictions"])
async def list_predictions(
    limit: int = Query(20, ge=1, le=100, description="Maximum number of recent predictions to return."),
    station: str | None = Query(None, max_length=120, description="Optional exact station name filter."),
) -> PredictionLogResponse:
    if not store.configured:
        return PredictionLogResponse(configured=False, count=0, items=[], error="Supabase is not configured on this deployment.")
    rows, err = await store.recent(limit=limit, station=station)
    if err:
        log_error(err)
        return PredictionLogResponse(configured=True, count=0, items=[], error=err)
    return PredictionLogResponse(configured=True, count=len(rows), items=rows)
