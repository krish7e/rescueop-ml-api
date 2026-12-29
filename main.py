"""Vercel FastAPI entrypoint.

Vercel's FastAPI preset looks for a top-level ``app`` variable in files such as
``main.py`` at the repository root and routes every request to it. Local
development: ``uvicorn main:app --reload``.
"""

from rescueop.main import app  # noqa: F401
