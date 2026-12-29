"""Train the RescueOP river-discharge model.

This is a faithful, reproducible port of ``notebooks/RescueOP.ipynb``:
the same cleaning rules, chronological 80/20 split, preprocessing pipeline
and HistGradientBoostingRegressor hyper-parameters are used, so re-running
this script on the original dataset reproduces the notebook model.

Usage:
    python train.py --data data/river_velocity_discharge_tele_hr_delhi_sw_gw_dl_2021_2025.csv
    python train.py --data data/updated.csv --version rescueop-hgb-2027.01.15

Outputs (written to ``--output-dir``, default ``model/``):
    flow_model.pkl   joblib pickled sklearn Pipeline (preprocessor + regressor)
    metadata.json    metrics, feature schema, stations, training info
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from rescueop.predictor import ARTIFACT_FORMAT, ROW_FEATURES, artifact_predict, build_serving_artifact

TARGET = "Total_discharge (m3/sec)"
WATER_LEVEL = "River Water Level (m)"
CAT_COLS = ["Station"]
NUM_COLS = [
    "Latitude",
    "Longitude",
    WATER_LEVEL,
    "Area (m2)",
    "Velocity (m/sec)",
    "hour",
    "month",
    "dayofyear",
]
FEATURE_COLS = CAT_COLS + NUM_COLS

# Hyper-parameters exactly as in RescueOP.ipynb
HGB_PARAMS = dict(max_iter=200, learning_rate=0.05, max_depth=10, random_state=42)
SPLIT_FRACTION = 0.8
OUTLIER_QUANTILE = 0.999


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_clean(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Replicate notebook cells 1-24 and return the clean modelling frame."""
    df = pd.read_csv(csv_path)
    rows_raw = int(len(df))

    # Cell 9: last row is an empty export artifact
    df = df[:-1]

    # Cell 11: identifier columns
    df = df.drop(columns=["State LGD Code", "District LGD Code", "SlNo"])

    # Cell 12: remove impossible sensor spikes (99.9th percentile) and
    # negative discharge readings.
    spike_cols = [WATER_LEVEL, "Area (m2)", "Velocity (m/sec)", TARGET]
    mask = df[TARGET] >= 0
    for col in spike_cols:
        upper = df[col].quantile(OUTLIER_QUANTILE)
        mask &= df[col] <= upper
    df_clean = df[mask].copy()
    rows_clean = int(len(df_clean))

    # Cell 15
    df = df_clean

    # Cell 23: drop constant categorical columns (all but Station)
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    constant_cols = [col for col in cat_cols if df[col].nunique() <= 1]
    df = df.drop(columns=constant_cols)

    # Cell 24: impute missing river water level with the median
    median_val = float(df[WATER_LEVEL].median())
    df[WATER_LEVEL] = df[WATER_LEVEL].fillna(median_val)

    info = {
        "rows_raw": rows_raw,
        "rows_after_outlier_filter": rows_clean,
        "dropped_constant_categorical": constant_cols,
        "water_level_median_impute_m": median_val,
    }
    return df, info


def derive_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cell 26: parse acquisition time (day-first) and derive calendar features."""
    df = df.copy()
    df["dt"] = pd.to_datetime(df["Data Acquisition Time"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)
    df["hour"] = df["dt"].dt.hour
    df["month"] = df["dt"].dt.month
    df["dayofyear"] = df["dt"].dt.dayofyear
    return df


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("reg", HistGradientBoostingRegressor(**HGB_PARAMS)),
        ]
    )


def train(csv_path: Path, output_dir: Path, version: str | None, save_model: bool = True) -> dict:
    print(f"[train] reading {csv_path}")
    df, clean_info = load_and_clean(csv_path)
    df_sorted = derive_time_features(df)
    print(f"[train] rows after cleaning: {clean_info['rows_after_outlier_filter']:,}; usable rows: {len(df_sorted):,}")

    split_idx = int(len(df_sorted) * SPLIT_FRACTION)
    X_train = df_sorted[FEATURE_COLS].iloc[:split_idx]
    X_test = df_sorted[FEATURE_COLS].iloc[split_idx:]
    y_train = df_sorted[TARGET].iloc[:split_idx]
    y_test = df_sorted[TARGET].iloc[split_idx:]

    model = build_pipeline()
    print(f"[train] fitting HistGradientBoostingRegressor on {len(X_train):,} rows ...")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(root_mean_squared_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))
    print(f"[eval] MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}")

    # Station catalogue (coordinates are constant per station in the dataset).
    # NOTE: the source CSV has swapped coordinate columns — its "Latitude"
    # column holds geographic longitude (~77.2E) and "Longitude" holds
    # geographic latitude (~28.6N). The model is trained on the raw columns
    # (as in the notebook); the catalogue stores true geographic coordinates so
    # the API can expose standard lat/lon and swap them back for inference.
    station_rows = (
        df_sorted.groupby("Station", dropna=True)
        .agg(source_latitude=("Latitude", "mean"), source_longitude=("Longitude", "mean"), samples=("Station", "size"))
        .reset_index()
        .sort_values("Station")
    )
    stations = [
        {
            "station": str(row.Station),
            "latitude": round(float(row.source_longitude), 6),
            "longitude": round(float(row.source_latitude), 6),
            "samples": int(row.samples),
        }
        for row in station_rows.itertuples(index=False)
    ]

    trained_at = datetime.now(timezone.utc)
    model_version = version or f"rescueop-hgb-{trained_at.strftime('%Y.%m.%d')}"

    # Package the fitted estimators into the lightweight serving artifact and
    # prove that it reproduces the Pipeline's predictions.
    artifact = build_serving_artifact(model, [s["station"] for s in stations])
    sample_rows = list(X_test.iloc[: min(2000, len(X_test))].itertuples(index=False, name=None))
    serving_preds = artifact_predict(artifact, sample_rows)
    max_diff = float(np.max(np.abs(serving_preds - preds[: len(serving_preds)]))) if len(sample_rows) else 0.0
    if max_diff > 1e-6:
        raise RuntimeError(f"serving artifact diverges from training pipeline (max diff {max_diff})")
    print(f"[export] serving artifact parity check on {len(sample_rows)} rows: max_abs_diff={max_diff:.2e}")

    target_desc = df_sorted[TARGET].describe(percentiles=[0.5, 0.95, 0.99])

    metadata = {
        "model_version": model_version,
        "model_name": "RiverDrift Discharge Regressor",
        "trained_at": trained_at.isoformat(),
        "algorithm": "HistGradientBoostingRegressor",
        "target": TARGET,
        "target_unit": "m3/sec",
        "features": {"categorical": CAT_COLS, "numeric": NUM_COLS},
        "coordinate_note": (
            "Source CSV columns 'Latitude' and 'Longitude' are swapped (raw 'Latitude' ~ 77.2E, "
            "raw 'Longitude' ~ 28.6N). The model uses raw columns as-is; the station catalogue "
            "and API expose true geographic latitude/longitude and swap back at inference."
        ),
        "stations": stations,
        "metrics": {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "split": "chronological 80/20",
        },
        "training": {
            **clean_info,
            "rows_used": int(len(df_sorted)),
            "outlier_quantile": OUTLIER_QUANTILE,
            "hgb_params": HGB_PARAMS,
            "random_state": HGB_PARAMS["random_state"],
            "dataset_file": csv_path.name,
            "dataset_sha256": sha256_file(csv_path),
            "onehot_categories": [str(c) for c in encoder.categories_[0].tolist()],
        },
        "target_distribution": {
            "min": float(target_desc["min"]),
            "p50": float(target_desc["50%"]),
            "p95": float(target_desc["95%"]),
            "p99": float(target_desc["99%"]),
            "max": float(target_desc["max"]),
            "mean": float(target_desc["mean"]),
            "std": float(target_desc["std"]),
        },
        "environment": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "artifact": {
            "file": "flow_model.pkl",
            "format": ARTIFACT_FORMAT,
            "row_features": ROW_FEATURES,
            "parity_max_abs_diff": max_diff,
        },
        "source_notebook": "notebooks/RescueOP.ipynb",
    }

    if save_model:
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "flow_model.pkl"
        joblib.dump(artifact, model_path, compress=3)
        metadata["artifact"]["size_bytes"] = int(model_path.stat().st_size)
        (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"[save] {model_path} ({model_path.stat().st_size / 1e6:.2f} MB)")
        print(f"[save] {output_dir / 'metadata.json'}")

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the RescueOP river discharge model")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/river_velocity_discharge_tele_hr_delhi_sw_gw_dl_2021_2025.csv"),
        help="Path to the training CSV from the National Water Data Portal",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("model"))
    parser.add_argument("--version", default=None, help="Model version string (default: rescueop-hgb-YYYY.MM.DD)")
    parser.add_argument("--no-save", action="store_true", help="Evaluate only; do not overwrite model artifacts")
    args = parser.parse_args()
    train(args.data, args.output_dir, args.version, save_model=not args.no_save)


if __name__ == "__main__":
    main()
