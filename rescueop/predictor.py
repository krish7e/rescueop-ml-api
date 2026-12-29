"""Serving-side prediction logic shared by training and the FastAPI app.

The trained artifact is a plain dictionary of fitted scikit-learn estimators
(OneHotEncoder, SimpleImputer, HistGradientBoostingRegressor) instead of a
pickled Pipeline. This keeps inference free of pandas and of any dependency on
training-time column names, which matters for Vercel's serverless bundle size.
"""

from __future__ import annotations

import warnings
from typing import Any, Sequence

import numpy as np

ARTIFACT_FORMAT = "rescueop-sklearn-v1"

# Order of the 9 values in each row passed to ``artifact_predict``:
#   [Station, Latitude, Longitude, River Water Level (m), Area (m2),
#    Velocity (m/sec), hour, month, dayofyear]
ROW_FEATURES = [
    "Station",
    "Latitude",
    "Longitude",
    "River Water Level (m)",
    "Area (m2)",
    "Velocity (m/sec)",
    "hour",
    "month",
    "dayofyear",
]


def build_serving_artifact(pipeline: Any, stations: Sequence[str]) -> dict[str, Any]:
    """Extract the fitted estimators from the notebook Pipeline."""
    prep = pipeline.named_steps["prep"]
    return {
        "artifact_format": ARTIFACT_FORMAT,
        "encoder": prep.named_transformers_["cat"],
        "imputer": prep.named_transformers_["num"],
        "regressor": pipeline.named_steps["reg"],
        "stations": list(stations),
        "row_features": list(ROW_FEATURES),
        "sklearn_version": __import__("sklearn").__version__,
    }


def artifact_predict(artifact: dict[str, Any], rows: Sequence[Sequence[Any]]) -> np.ndarray:
    """Predict discharge (m3/sec) for rows laid out as ``ROW_FEATURES``."""
    if not rows:
        return np.empty(0, dtype=np.float64)
    cat = np.array([[str(row[0])] for row in rows], dtype=object)
    num = np.asarray([[float(v) for v in row[1:]] for row in rows], dtype=np.float64)
    # The estimators were fitted on a DataFrame (so sklearn stores feature
    # names); feeding plain arrays is intentional and only triggers a benign
    # "X does not have valid feature names" warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        x_cat = np.asarray(artifact["encoder"].transform(cat), dtype=np.float64)
        x_num = np.asarray(artifact["imputer"].transform(num), dtype=np.float64)
        features = np.hstack([x_cat, x_num]) if x_cat.size else x_num
        return np.asarray(artifact["regressor"].predict(features), dtype=np.float64)
