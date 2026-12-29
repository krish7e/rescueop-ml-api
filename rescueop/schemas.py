"""Pydantic request/response models for the RescueOP ML API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "station": "Mall Road Bridge",
                "latitude": 28.698,
                "longitude": 77.209,
                "water_level_m": 2.1,
                "area_m2": 52.4,
                "velocity_mps": 0.86,
                "timestamp": "2026-07-15T09:00:00+05:30",
                "client_id": "riverdrift-web",
            }
        },
    )

    station: str = Field(
        ...,
        min_length=1,
        max_length=120,
        description="Monitoring station name. Known training stations are one-hot encoded; unknown names fall back to the numeric features only.",
    )
    latitude: float = Field(..., ge=-90, le=90, description="Latitude of the station / observation point.")
    longitude: float = Field(..., ge=-180, le=180, description="Longitude of the station / observation point.")
    water_level_m: float = Field(..., ge=-20, le=500, description="River water level in metres.")
    area_m2: float = Field(..., ge=0, le=1e8, description="River cross-section area in square metres.")
    velocity_mps: float = Field(..., ge=0, le=100, description="Flow velocity in metres per second.")
    timestamp: datetime | None = Field(
        default=None,
        description="Observation time (ISO 8601). Timezone-aware values are converted to IST (Asia/Kolkata) to match the training timestamps; defaults to now (IST).",
    )
    client_id: str | None = Field(default=None, max_length=120, description="Optional caller identifier saved with the prediction log.")


class BatchPredictRequest(BaseModel):
    items: list[PredictRequest] = Field(..., min_length=1, max_length=100, description="1-100 prediction requests.")


class PredictionResponse(BaseModel):
    id: str = Field(..., description="Prediction id (also the primary key of the Supabase log row when persisted).")
    created_at: datetime
    station: str
    station_known: bool
    nearest_station: str | None = Field(default=None, description="Nearest training station when the requested station is unknown.")
    nearest_station_distance_km: float | None = None
    predicted_discharge_m3s: float = Field(..., description="Model-predicted total discharge in m3/sec (clamped at 0).")
    raw_model_output_m3s: float = Field(..., description="Unclamped regressor output in m3/sec.")
    physics_discharge_m3s: float = Field(..., description="Reference Q = area x velocity in m3/sec.")
    model_version: str
    feature_timestamp: datetime = Field(..., description="Timestamp used to derive hour / month / dayofyear features.")
    features: dict[str, float | int] = Field(
        ...,
        description="Exact raw feature values fed to the model. Note: the source dataset swapped coordinate columns, so feature 'Latitude' is the geographic longitude and feature 'Longitude' is the geographic latitude.",
    )
    persisted: bool = Field(..., description="True when the prediction was written to the Supabase log.")


class BatchPredictResponse(BaseModel):
    count: int
    persisted_count: int
    model_version: str
    predictions: list[PredictionResponse]


class PredictionLogResponse(BaseModel):
    configured: bool
    count: int
    items: list[dict[str, Any]]
    error: str | None = None


class StationOut(BaseModel):
    station: str
    latitude: float
    longitude: float
    samples: int


class StationsResponse(BaseModel):
    model_version: str
    count: int
    stations: list[StationOut]
