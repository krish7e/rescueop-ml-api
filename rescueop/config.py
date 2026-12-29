"""Runtime configuration (environment variables with sensible defaults)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    model_version_override: str
    supabase_url: str
    supabase_key: str
    supabase_key_kind: str
    supabase_table: str
    allowed_origins: tuple[str, ...]
    http_timeout_s: float


def load_settings() -> Settings:
    # A secret/service-role key is preferred when present; otherwise the
    # publishable (anon) key is used and row-level security on the prediction
    # table restricts access to append + read.
    secret = os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or ""
    publishable = (
        os.getenv("SUPABASE_PUBLISHABLE_KEY")
        or os.getenv("SUPABASE_ANON_KEY")
        or os.getenv("SUPABASE_KEY")
        or ""
    )
    key = secret or publishable
    kind = "secret" if secret else ("publishable" if publishable else "none")

    model_dir = Path(os.getenv("RESCUEOP_MODEL_DIR") or os.getenv("MODEL_DIR") or (ROOT_DIR / "model"))
    origins = _csv(os.getenv("ALLOWED_ORIGINS", "*")) or ("*",)

    return Settings(
        model_dir=model_dir,
        model_version_override=os.getenv("MODEL_VERSION", "").strip(),
        supabase_url=os.getenv("SUPABASE_URL", "").strip().rstrip("/"),
        supabase_key=key.strip(),
        supabase_key_kind=kind,
        supabase_table=os.getenv("SUPABASE_TABLE", "ml_discharge_predictions").strip(),
        allowed_origins=origins,
        http_timeout_s=float(os.getenv("SUPABASE_TIMEOUT_S", "8")),
    )


settings = load_settings()
