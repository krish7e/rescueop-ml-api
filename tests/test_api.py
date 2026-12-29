"""Hermetic API tests (no network / Supabase writes).

Run with:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import rescueop.main as main_module
from rescueop.db import PredictionStore

METADATA = json.loads((Path(__file__).resolve().parent.parent / "model" / "metadata.json").read_text(encoding="utf-8"))

VALID = {
    "station": "Mall Road Bridge",
    "latitude": 28.698,
    "longitude": 77.209,
    "water_level_m": 2.1,
    "area_m2": 52.4,
    "velocity_mps": 0.86,
    "timestamp": "2026-07-15T09:00:00+05:30",
}


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Force an unconfigured store so tests never touch Supabase.
        cls._original_store = main_module.store
        main_module.store = PredictionStore("", "", "ml_discharge_predictions")
        cls.client = TestClient(main_module.app)

    @classmethod
    def tearDownClass(cls) -> None:
        main_module.store = cls._original_store

    def test_health(self) -> None:
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertTrue(body["model_loaded"])
        self.assertEqual(body["model_version"], METADATA["model_version"])
        self.assertFalse(body["supabase_configured"])

    def test_stations(self) -> None:
        res = self.client.get("/api/stations")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["count"], len(METADATA["stations"]))
        mall = next(s for s in body["stations"] if s["station"] == "Mall Road Bridge")
        # Geographic coordinates (not the swapped raw CSV columns)
        self.assertAlmostEqual(mall["latitude"], 28.698, places=3)
        self.assertAlmostEqual(mall["longitude"], 77.209, places=3)

    def test_predict_known_station(self) -> None:
        payload = dict(VALID, station="mall road bridge")  # case-insensitive lookup
        res = self.client.post("/api/predict", json=payload)
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["station"], "Mall Road Bridge")
        self.assertTrue(body["station_known"])
        self.assertFalse(body["persisted"])
        self.assertGreater(body["predicted_discharge_m3s"], 0)
        self.assertAlmostEqual(body["physics_discharge_m3s"], 52.4 * 0.86, places=3)
        self.assertEqual(body["features"]["hour"], 9)
        self.assertEqual(body["features"]["dayofyear"], 196)
        self.assertEqual(body["features"]["Latitude"], 77.209)  # raw model feature order

    def test_predict_unknown_station_suggests_nearest(self) -> None:
        payload = dict(VALID, station="Some New Drain", latitude=26.192, longitude=91.745)
        res = self.client.post("/api/predict", json=payload)
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertFalse(body["station_known"])
        self.assertIsNotNone(body["nearest_station"])
        self.assertGreater(body["nearest_station_distance_km"], 1000)

    def test_batch(self) -> None:
        res = self.client.post("/api/predict/batch", json={"items": [VALID, dict(VALID, station="Unknown")]})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["count"], 2)
        self.assertEqual(body["persisted_count"], 0)
        self.assertEqual(len(body["predictions"]), 2)

    def test_validation(self) -> None:
        res = self.client.post("/api/predict", json=dict(VALID, velocity_mps=-1))
        self.assertEqual(res.status_code, 422)
        res = self.client.post("/api/predict/batch", json={"items": []})
        self.assertEqual(res.status_code, 422)

    def test_predictions_log_unconfigured(self) -> None:
        res = self.client.get("/api/predictions")
        self.assertEqual(res.status_code, 200)
        self.assertFalse(res.json()["configured"])


if __name__ == "__main__":
    unittest.main()
