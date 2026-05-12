"""
config.py
═════════
Centralised configuration for PersonaJob AI.
All settings are loaded from environment variables (.env locally,
GitHub Secrets in CI) via Pydantic BaseSettings — no hardcoded values.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

# Load .env file when running locally
load_dotenv(Path(__file__).parent.parent / ".env")

# ── Project root paths ────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
CHROMA_DIR   = PROJECT_ROOT / "chroma_db"
REPORTS_DIR  = PROJECT_ROOT / "reports"
LOGS_DIR     = PROJECT_ROOT / "logs"
CV_DATA_DIR  = PROJECT_ROOT / "cv_data"

# Ensure directories exist at import time
for _d in (CHROMA_DIR, REPORTS_DIR, LOGS_DIR, CV_DATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    """All runtime configuration — loaded from env vars."""

    # ── Groq (LLM inference — replaces Gemini for all LLM calls) ─────
    # Groq is free at 14,400 req/day. Model: LLaMA 3.3 70B Versatile
    # Get your key at: https://console.groq.com/keys
    groq_api_key: str = Field("", env="GROQ_API_KEY")
    groq_model: str = Field("llama-3.3-70b-versatile", env="GROQ_MODEL")

    # ── Embeddings (local sentence-transformers — Groq has no embed API) ─
    # Runs fully offline on CPU. No API key needed.
    # Model produces 384-dim vectors; fast enough for daily pipeline.
    embedding_model: str = Field(
        "all-MiniLM-L6-v2", env="EMBEDDING_MODEL"
    )

    # ── Adzuna ────────────────────────────────────────────────────
    adzuna_app_id: str = Field("", env="ADZUNA_APP_ID")
    adzuna_api_key: str = Field("", env="ADZUNA_API_KEY")
    adzuna_country: str = Field("in", env="ADZUNA_COUNTRY")  # India
    adzuna_results_per_page: int = Field(50, env="MAX_JOBS_PER_SOURCE")

    # ── JSearch ───────────────────────────────────────────────────
    jsearch_api_key: str = Field("", env="JSEARCH_API_KEY")

    # ── Gmail ─────────────────────────────────────────────────────
    recipient_email: str = Field("", env="RECIPIENT_EMAIL")
    sender_email: str = Field("", env="SENDER_EMAIL")
    gmail_token_b64: str = Field("", env="GMAIL_TOKEN_B64")  # CI/CD token

    # ── Pipeline ──────────────────────────────────────────────────
    match_threshold: int = Field(70, env="MATCH_THRESHOLD")
    max_jobs_per_source: int = Field(50, env="MAX_JOBS_PER_SOURCE")
    top_k_chunks: int = Field(5)           # CV chunks retrieved per job
    max_retry_attempts: int = Field(3)     # API retry attempts
    retry_wait_min: float = Field(2.0)     # seconds
    retry_wait_max: float = Field(30.0)    # seconds

    # ── ChromaDB ──────────────────────────────────────────────────
    chroma_cv_collection: str = Field("cv_knowledge_base")
    chroma_seen_jobs_collection: str = Field("seen_job_hashes")  # long-term memory

    @field_validator("match_threshold")
    @classmethod
    def validate_threshold(cls, v: int) -> int:
        if not (0 <= v <= 100):
            raise ValueError("MATCH_THRESHOLD must be between 0 and 100")
        return v

    model_config = {"env_file": ".env", "case_sensitive": False}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()
