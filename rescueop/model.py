"""Model loading and inference wrapper."""

from __future__ import annotations

import json
import math
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np

from .config import settings
from .predictor import ARTIFACT_FORMAT, artifact_predict
from .schemas import PredictRequest

IST = ZoneInfo("Asia/Kolkata")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_feature_time(ts: datetime | None) -> datetime:
    """Return the observation time as IST wall-clock time (training convention)."""
    if ts is None:
        return datetime.now(IST)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=IST)
    return ts.astimezone(IST)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(min(1.0, math.sqrt(a)))


class ModelService:
    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = model_dir or settings.model_dir
        self.model_path = self.model_dir / "flow_model.pkl"
        self.metadata_path = self.model_dir / "metadata.json"
        self.artifact: dict[str, Any] | None = None
        self.metadata: dict[str, Any] = {}
        self.load_error: str | None = None
        self._stations: list[dict[str, Any]] = []
        self._station_lookup: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        try:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            artifact = joblib.load(self.model_path)
            if not isinstance(artifact, dict) or artifact.get("artifact_format") != ARTIFACT_FORMAT:
                raise ValueError("Unsupported model artifact format; re-run train.py")
            stations = metadata.get("stations") or []
            if not stations:
                raise ValueError("metadata.json has no station catalogue")
            self.metadata = metadata
            self.artifact = artifact
            self._stations = stations
            self._station_lookup = {str(s["station"]).casefold(): s for s in stations}
            self.load_error = None
        except Exception as exc:  # keep the service up so /health can explain the failure
            self.artifact = None
            self.load_error = f"{type(exc).__name__}: {exc}"
            print(f"[rescueop] model failed to load: {self.load_error}", file=sys.stderr)

    @property
    def loaded(self) -> bool:
        return self.artifact is not None

    @property
    def model_version(self) -> str:
        return settings.model_version_override or str(self.metadata.get("model_version", "unknown"))

    @property
    def model_name(self) -> str:
        return str(self.metadata.get("model_name", "RiverDrift Discharge Regressor"))

    def stations(self) -> list[dict[str, Any]]:
        return [dict(s) for s in self._stations]

    def info(self) -> dict[str, Any]:
        payload = dict(self.metadata)
        payload.update(
            {
                "model_version": self.model_version,
                "loaded": self.loaded,
                "load_error": self.load_error,
                "serving": {
                    "artifact_file": self.model_path.name,
                    "artifact_size_bytes": self.model_path.stat().st_size if self.model_path.exists() else None,
                    "known_station_count": len(self._stations),
                },
            }
        )
        return payload

    # ---------------------------------------------------------------- helpers
    def _nearest_station(self, lat: float, lon: float) -> tuple[str | None, float | None]:
        best: dict[str, Any] | None = None
        best_km = math.inf
        for st in self._stations:
            d = haversine_km(lat, lon, float(st["latitude"]), float(st["longitude"]))
            if d < best_km:
                best, best_km = st, d
        if best is None:
            return None, None
        return str(best["station"]), round(best_km, 2)

    def _resolve_station(self, raw: str) -> tuple[str, bool]:
        name = raw.strip()
        hit = self._station_lookup.get(name.casefold())
        if hit is not None:
            return str(hit["station"]), True
        return name, False

    # ---------------------------------------------------------------- predict
    def predict(self, requests: list[PredictRequest]) -> list[dict[str, Any]]:
        if not self.loaded:
            raise RuntimeError(f"Model is not loaded ({self.load_error})")

        rows: list[list[Any]] = []
        prepared: list[dict[str, Any]] = []
        for req in requests:
            dt = to_feature_time(req.timestamp)
            canonical, known = self._resolve_station(req.station)
            nearest, nearest_km = (None, None)
            if not known:
                nearest, nearest_km = self._nearest_station(req.latitude, req.longitude)
            # The source CSV has its coordinate columns swapped ("Latitude"
            # holds ~77.2E longitude, "Longitude" holds ~28.6N latitude). The
            # API accepts standard geographic coordinates, so swap them back
            # into the raw feature order the model was trained on.
            rows.append(
                [
                    canonical,
                    req.longitude,
                    req.latitude,
                    req.water_level_m,
                    req.area_m2,
                    req.velocity_mps,
                    dt.hour,
                    dt.month,
                    dt.timetuple().tm_yday,
                ]
            )
            prepared.append(
                {
                    "station": canonical,
                    "station_known": known,
                    "nearest_station": nearest,
                    "nearest_station_distance_km": nearest_km,
                    "feature_timestamp": dt,
                }
            )

        raw_outputs = artifact_predict(self.artifact, rows)

        results: list[dict[str, Any]] = []
        for req, meta, raw in zip(requests, prepared, raw_outputs):
            raw_value = float(raw)
            dt: datetime = meta["feature_timestamp"]
            results.append(
                {
                    "id": str(uuid.uuid4()),
                    "station": meta["station"],
                    "station_known": meta["station_known"],
                    "nearest_station": meta["nearest_station"],
                    "nearest_station_distance_km": meta["nearest_station_distance_km"],
                    "predicted_discharge_m3s": round(max(0.0, raw_value), 4),
                    "raw_model_output_m3s": round(raw_value, 4),
                    "physics_discharge_m3s": round(req.area_m2 * req.velocity_mps, 4),
                    "model_version": self.model_version,
                    "feature_timestamp": dt,
                    # Raw model features (the dataset's "Latitude" feature is
                    # geographic longitude and vice versa; see row construction).
                    "features": {
                        "Latitude": req.longitude,
                        "Longitude": req.latitude,
                        "River Water Level (m)": req.water_level_m,
                        "Area (m2)": req.area_m2,
                        "Velocity (m/sec)": req.velocity_mps,
                        "hour": dt.hour,
                        "month": dt.month,
                        "dayofyear": dt.timetuple().tm_yday,
                    },
                }
            )
        return results
