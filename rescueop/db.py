"""Minimal Supabase (PostgREST) client for logging predictions."""

from __future__ import annotations

import sys
from typing import Any

import httpx


class PredictionStore:
    def __init__(self, url: str, key: str, table: str, timeout_s: float = 8.0, key_kind: str = "none") -> None:
        self.url = (url or "").rstrip("/")
        self.key = key or ""
        self.table = table
        self.timeout_s = timeout_s
        self.key_kind = key_kind
        self.configured = bool(self.url and self.key)

    def _headers(self, prefer: str | None = None) -> dict[str, str]:
        headers = {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if prefer:
            headers["Prefer"] = prefer
        return headers

    @property
    def _table_url(self) -> str:
        return f"{self.url}/rest/v1/{self.table}"

    async def insert(self, records: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], str | None]:
        """Append records; returns (rows_by_id, error_message)."""
        if not self.configured:
            return {}, "Supabase is not configured"
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(
                    self._table_url,
                    headers=self._headers("return=representation"),
                    json=records,
                )
            if resp.status_code not in (200, 201):
                return {}, f"Supabase insert failed ({resp.status_code}): {resp.text[:300]}"
            rows = resp.json()
            return {str(row["id"]): row for row in rows if isinstance(row, dict) and "id" in row}, None
        except Exception as exc:  # network errors must never break prediction responses
            return {}, f"Supabase insert error: {type(exc).__name__}: {exc}"

    async def recent(self, limit: int = 20, station: str | None = None) -> tuple[list[dict[str, Any]], str | None]:
        if not self.configured:
            return [], "Supabase is not configured"
        params: dict[str, str] = {
            "select": "*",
            "order": "created_at.desc",
            "limit": str(limit),
        }
        if station:
            params["station"] = f"eq.{station}"
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.get(self._table_url, headers=self._headers(), params=params)
            if resp.status_code != 200:
                return [], f"Supabase select failed ({resp.status_code}): {resp.text[:300]}"
            data = resp.json()
            return (data if isinstance(data, list) else []), None
        except Exception as exc:
            return [], f"Supabase select error: {type(exc).__name__}: {exc}"

    async def check(self) -> tuple[bool, str | None]:
        if not self.configured:
            return False, "Supabase is not configured"
        try:
            async with httpx.AsyncClient(timeout=min(self.timeout_s, 5.0)) as client:
                resp = await client.get(
                    self._table_url,
                    headers=self._headers(),
                    params={"select": "id", "limit": "1"},
                )
            if resp.status_code != 200:
                return False, f"Supabase health check failed ({resp.status_code})"
            return True, None
        except Exception as exc:
            return False, f"Supabase health check error: {type(exc).__name__}"


def log_error(message: str) -> None:
    print(f"[rescueop] {message}", file=sys.stderr)
