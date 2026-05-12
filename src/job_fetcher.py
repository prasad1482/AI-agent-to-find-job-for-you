"""
job_fetcher.py
══════════════
Module 2 — Autonomous Job Data Fetcher

Declarative tool definitions for fetching AI/ML job listings from:
  1. Adzuna API       (primary  — 1000 calls/month free)
  2. JSearch RapidAPI (backup   — 200 calls/month free)

Features:
  - Role-aware tool access: tools are READ-ONLY, no write operations
  - URL-hash deduplication via ChromaDB long-term memory
  - Exponential backoff retries via tenacity
  - Structured JobListing dataclass output
  - Observability logging for every tool invocation

Role-aware access policy:
  Tools in this module ONLY fetch data. They do not send emails,
  modify databases, or perform any write operations outside of
  updating the seen-jobs hash store. This is the "read-only" guardrail.
"""

from __future__ import annotations

import hashlib
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
import requests
# NOTE: SeenJobsMemory uses 384-dim placeholder vectors to match
# the sentence-transformers embedding space (all-MiniLM-L6-v2).
# ChromaDB enforces consistent vector dimensions within a collection.
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_log,
    after_log,
)

sys.path.insert(0, str(Path(__file__).parent))
from config import CHROMA_DIR, get_settings
from logger import get_logger, log_tool_call

log = get_logger("job_fetcher")
settings = get_settings()


# ─────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────

@dataclass
class JobListing:
    """Normalised job listing — source-agnostic schema."""
    job_id: str          # SHA-256 hash of apply_url (deduplication key)
    title: str
    company: str
    location: str
    description: str
    apply_url: str
    posted_date: str
    source: str          # "adzuna" | "jsearch"
    salary_min: float | None = None
    salary_max: float | None = None
    job_type: str = ""   # "full-time", "remote", etc.
    tags: list[str] = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────
# Long-term memory: seen-jobs deduplication store
# ─────────────────────────────────────────────────────────────────

class SeenJobsMemory:
    """
    Persistent store of processed job URL hashes using ChromaDB.
    Prevents the same job from generating duplicate notifications
    across multiple daily runs (long-term memory layer).
    """

    def __init__(self):
        self._client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_seen_jobs_collection,
            metadata={"description": "Hashes of processed job URLs — long-term memory"},
        )
        log.debug(f"SeenJobsMemory: {self._collection.count()} jobs in memory")

    def is_seen(self, job_id: str) -> bool:
        """Return True if this job_id has been processed before."""
        result = self._collection.get(ids=[job_id])
        return len(result["ids"]) > 0

    def mark_seen(self, job_id: str, title: str, company: str, date: str) -> None:
        """Record that this job has been processed."""
        self._collection.upsert(
            ids=[job_id],
            documents=[f"{company} — {title}"],
            metadatas=[{"title": title, "company": company, "date": date}],
            embeddings=[[0.0] * 384],  # 384-dim: matches all-MiniLM-L6-v2 (sentence-transformers)
        )

    def mark_seen_bulk(self, jobs: list[JobListing]) -> None:
        """Bulk-mark multiple jobs as seen after pipeline run."""
        if not jobs:
            return
        self._collection.upsert(
            ids=[j.job_id for j in jobs],
            documents=[f"{j.company} — {j.title}" for j in jobs],
            metadatas=[{"title": j.title, "company": j.company, "date": j.posted_date} for j in jobs],
            embeddings=[[0.0] * 384] * len(jobs),  # 384-dim: matches all-MiniLM-L6-v2
        )
        log.info(f"Long-term memory updated — {len(jobs)} jobs marked as seen")

    def total_seen(self) -> int:
        return self._collection.count()


# ─────────────────────────────────────────────────────────────────
# Retry decorator (API reliability guardrail)
# ─────────────────────────────────────────────────────────────────

def _api_retry():
    """Tenacity retry decorator: exponential backoff for HTTP errors."""
    return retry(
        retry=retry_if_exception_type((requests.Timeout, requests.ConnectionError, requests.HTTPError)),
        stop=stop_after_attempt(settings.max_retry_attempts),
        wait=wait_exponential(multiplier=1, min=settings.retry_wait_min, max=settings.retry_wait_max),
        reraise=True,
    )


# ─────────────────────────────────────────────────────────────────
# Tool 1: Adzuna API fetcher (READ-ONLY)
# ─────────────────────────────────────────────────────────────────

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"

AI_ML_QUERIES = [
    "AI engineer",
    "machine learning engineer",
    "LLM engineer",
    "generative AI engineer",
    "NLP engineer",
    "MLOps engineer",
]


@_api_retry()
def _adzuna_request(query: str, page: int = 1) -> dict[str, Any]:
    """
    READ-ONLY tool: Fetch one page of Adzuna results.
    Guardrail: This function only performs GET requests.
    """
    url = f"{ADZUNA_BASE}/{settings.adzuna_country}/search/{page}"
    params = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_api_key,
        "results_per_page": min(settings.max_jobs_per_source, 50),
        "what": query,
        "where": "India",
        "content-type": "application/json",
    }
    log_tool_call(log, "adzuna_api_get", {"query": query, "page": page})
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def fetch_from_adzuna() -> list[JobListing]:
    """
    Declarative Adzuna tool — fetches AI/ML jobs for all configured queries.
    Returns normalised JobListing objects. READ-ONLY.
    """
    log.info("TOOL: fetch_from_adzuna — starting Adzuna job fetch")
    jobs: list[JobListing] = []
    seen_urls: set[str] = set()

    for query in AI_ML_QUERIES:
        try:
            data = _adzuna_request(query, page=1)
            results = data.get("results", [])
            log.info(f"  Adzuna query '{query}': {len(results)} results")

            for item in results:
                url = item.get("redirect_url", "")
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)

                job_id = hashlib.sha256(url.encode()).hexdigest()[:32]
                job = JobListing(
                    job_id=job_id,
                    title=item.get("title", "Unknown Title"),
                    company=item.get("company", {}).get("display_name", "Unknown Company"),
                    location=item.get("location", {}).get("display_name", "India"),
                    description=(item.get("description") or "")[:2000],
                    apply_url=url,
                    posted_date=item.get("created", "")[:10],
                    source="adzuna",
                    salary_min=item.get("salary_min"),
                    salary_max=item.get("salary_max"),
                    job_type=item.get("contract_time", ""),
                )
                jobs.append(job)

        except Exception as e:
            log.error(f"  Adzuna query '{query}' failed: {e}")
            continue

        time.sleep(0.5)  # Polite rate limiting

    log.info(f"Adzuna fetch complete — {len(jobs)} unique jobs retrieved")
    return jobs


# ─────────────────────────────────────────────────────────────────
# Tool 2: JSearch (RapidAPI) fetcher (READ-ONLY)
# ─────────────────────────────────────────────────────────────────

JSEARCH_BASE = "https://jsearch.p.rapidapi.com/search"

JSEARCH_QUERIES = [
    "AI ML engineer India remote",
    "LLM generative AI engineer India",
    "RAG machine learning India",
]


@_api_retry()
def _jsearch_request(query: str) -> dict[str, Any]:
    """
    READ-ONLY tool: Fetch JSearch results for a query.
    Guardrail: This function only performs GET requests.
    """
    headers = {
        "X-RapidAPI-Key": settings.jsearch_api_key,
        "X-RapidAPI-Host": "jsearch.p.rapidapi.com",
    }
    params = {
        "query": query,
        "page": "1",
        "num_pages": "1",
        "date_posted": "today",
        "remote_jobs_only": "false",
    }
    log_tool_call(log, "jsearch_api_get", {"query": query})
    resp = requests.get(JSEARCH_BASE, headers=headers, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def fetch_from_jsearch() -> list[JobListing]:
    """
    Declarative JSearch tool — fetches AI/ML jobs as a backup source.
    Returns normalised JobListing objects. READ-ONLY.
    """
    log.info("TOOL: fetch_from_jsearch — starting JSearch job fetch")
    jobs: list[JobListing] = []
    seen_urls: set[str] = set()

    for query in JSEARCH_QUERIES:
        try:
            data = _jsearch_request(query)
            results = data.get("data", [])
            log.info(f"  JSearch query '{query}': {len(results)} results")

            for item in results:
                url = item.get("job_apply_link") or item.get("job_google_link", "")
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)

                job_id = hashlib.sha256(url.encode()).hexdigest()[:32]

                # Build location string
                city = item.get("job_city") or ""
                country = item.get("job_country") or "India"
                is_remote = item.get("job_is_remote", False)
                location = f"{city}, {country}" if city else country
                if is_remote:
                    location += " (Remote)"

                # Combine description + highlights
                desc_parts = [item.get("job_description") or ""]
                highlights = item.get("job_highlights", {})
                if highlights.get("Qualifications"):
                    desc_parts.append("Requirements: " + ", ".join(highlights["Qualifications"]))
                if highlights.get("Responsibilities"):
                    desc_parts.append("Responsibilities: " + ", ".join(highlights["Responsibilities"]))

                job = JobListing(
                    job_id=job_id,
                    title=item.get("job_title", "Unknown Title"),
                    company=item.get("employer_name", "Unknown Company"),
                    location=location,
                    description="\n".join(desc_parts)[:2000],
                    apply_url=url,
                    posted_date=item.get("job_posted_at_datetime_utc", "")[:10],
                    source="jsearch",
                    job_type="Remote" if is_remote else item.get("job_employment_type", ""),
                )
                jobs.append(job)

        except Exception as e:
            log.error(f"  JSearch query '{query}' failed: {e}")
            continue

        time.sleep(0.3)

    log.info(f"JSearch fetch complete — {len(jobs)} unique jobs retrieved")
    return jobs


# ─────────────────────────────────────────────────────────────────
# Main fetch orchestrator
# ─────────────────────────────────────────────────────────────────

def fetch_new_jobs(memory: SeenJobsMemory) -> list[JobListing]:
    """
    Orchestrates both job sources, deduplicates across sources,
    and filters out already-seen jobs using long-term memory.

    Returns only NEW, unseen jobs ready for matching.
    """
    log.info("=" * 60)
    log.info("Job Fetcher — starting dual-source fetch")
    log.info("=" * 60)
    log.info(f"Long-term memory: {memory.total_seen()} previously seen jobs on record")

    # Fetch from both sources
    all_jobs: list[JobListing] = []

    try:
        adzuna_jobs = fetch_from_adzuna()
        all_jobs.extend(adzuna_jobs)
    except Exception as e:
        log.error(f"Adzuna source failed entirely: {e}")

    try:
        jsearch_jobs = fetch_from_jsearch()
        all_jobs.extend(jsearch_jobs)
    except Exception as e:
        log.warning(f"JSearch source failed entirely (non-critical backup): {e}")

    # Cross-source deduplication by job_id
    seen_ids: set[str] = set()
    deduped: list[JobListing] = []
    for job in all_jobs:
        if job.job_id not in seen_ids:
            seen_ids.add(job.job_id)
            deduped.append(job)

    log.info(f"After cross-source dedup: {len(deduped)} unique jobs (was {len(all_jobs)})")

    # Filter out jobs seen in previous runs (long-term memory)
    new_jobs = [j for j in deduped if not memory.is_seen(j.job_id)]
    skipped = len(deduped) - len(new_jobs)

    log.info(f"After long-term memory filter: {len(new_jobs)} NEW jobs ({skipped} already processed)")
    log.info("Job Fetcher complete")
    return new_jobs
