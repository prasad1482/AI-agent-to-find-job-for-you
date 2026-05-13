"""
matcher.py — Module 3: RAG Semantic Matching Engine (ReAct Pattern)

WHY CHANGED from Gemini → Groq + sentence-transformers:
  - Embeddings (CVRetriever._embed): Groq has no embedding API.
    sentence-transformers 'all-MiniLM-L6-v2' runs locally, same model
    used in cv_embedder.py so vectors are in the same 384-dim space.
  - LLM scoring (GeminiRanker → GroqRanker): Groq's LLaMA 3.3 70B
    is faster (tokens/sec), free at 14,400 req/day, and returns
    clean JSON reliably. Temperature=0 for deterministic scoring.

ReAct loop per job:
  REASON → What CV chunks are relevant?
  ACT    → Retrieve from ChromaDB (Step A — sentence-transformers query embed)
  REASON → How well do I match?
  ACT    → Score via Groq LLaMA 3.3 70B (Step B — structured JSON)
  REASON → Score >= threshold?
  ACT    → Accept or reject
"""
from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from groq import Groq
from sentence_transformers import SentenceTransformer
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

sys.path.insert(0, str(Path(__file__).parent))
from config import CHROMA_DIR, get_settings
from job_fetcher import JobListing
from logger import get_logger, log_match_score, log_tool_call

log      = get_logger("matcher")
settings = get_settings()


# ── Data structures ───────────────────────────────────────────────

@dataclass
class MatchResult:
    job:             JobListing
    match_score:     int
    reasons:         list[str]
    missing_skills:  list[str]
    retrieved_chunks: list[str] = field(default_factory=list)
    accepted:        bool = False

    def __post_init__(self):
        self.accepted = self.match_score >= settings.match_threshold


# ── Shared embedding model (singleton — loaded once per process) ──

_embed_model: SentenceTransformer | None = None

def _get_embed_model() -> SentenceTransformer:
    """
    WHY singleton: SentenceTransformer loads ~90 MB weights from disk.
    Loading once and reusing across all jobs saves ~30s on 50 jobs.
    """
    global _embed_model
    if _embed_model is None:
        log.info(f"Loading embedding model: {settings.embedding_model}")
        _embed_model = SentenceTransformer(settings.embedding_model)
        log.info("Embedding model ready")
    return _embed_model


# ── ReAct Step A: CV Retriever ────────────────────────────────────

class CVRetriever:
    """
    Tool: retrieve top-K CV chunks via sentence-transformers + ChromaDB.

    WHY sentence-transformers here (not Groq):
      Query embeddings MUST be in the same vector space as the stored
      CV chunk embeddings (both use all-MiniLM-L6-v2, 384-dim).
      Using a different model would return meaningless similarity scores.
    """

    def __init__(self):
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        try:
            self._col = client.get_collection(name=settings.chroma_cv_collection)
            log.info(f"CVRetriever: '{settings.chroma_cv_collection}' "
                     f"({self._col.count()} docs)")
        except Exception:
            log.error("CV collection not found. Run: python src/cv_embedder.py first.")
            raise

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        k   = top_k or settings.top_k_chunks
        log_tool_call(log, "sentence_transformers_encode_query",
                      {"top_k": k, "preview": query[:80]})

        model     = _get_embed_model()
        query_vec = model.encode(query[:2000]).tolist()  # 384-dim

        log_tool_call(log, "chromadb_query", {"top_k": k})
        res = self._col.query(
            query_embeddings=[query_vec],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        chunks = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            chunks.append({
                "text":       doc,
                "section":    meta.get("section", ""),
                "source":     meta.get("source", "cv"),
                "similarity": round(1 - dist, 4),
            })
        log.debug(f"Retrieved {len(chunks)} chunks; "
                  f"top_sim={chunks[0]['similarity'] if chunks else 'N/A'}")
        return chunks


# ── ReAct Step B: Groq LLM Ranker ────────────────────────────────

SCORE_PROMPT = """\
You are a senior technical recruiter evaluating a candidate's fit for a job.

CANDIDATE PROFILE (excerpts from CV + preference profile):
{cv_chunks}

JOB:
Title: {title}
Company: {company}
Location: {location}
Description:
{description}

SCORING RUBRIC:
90-100 = Near-perfect fit (almost all skills match, role + location aligned)
70-89  = Strong fit (most requirements met, minor gaps)
50-69  = Moderate fit (some skills match, notable gaps)
0-49   = Poor fit (wrong domain, major skill gaps, or seniority mismatch)

Also consider: target roles (AI/ML/LLM/GenAI), salary (12 LPA+), location preferences.

Return ONLY valid JSON — no markdown, no explanation outside JSON:
{{
  "match_score": <integer 0-100>,
  "reasons": ["<reason 1>", "<reason 2>", "<reason 3>"],
  "missing_skills": ["<missing skill 1>", "<missing skill 2>"],
  "recommendation": "<one-sentence advice for the candidate>"
}}"""


class GroqRanker:
    """
    Tool: LLM re-ranking via Groq LLaMA 3.3 70B — returns structured JSON.

    WHY Groq instead of Gemini:
      1. No Google dependency — simpler stack (you already know Groq from other projects)
      2. Groq is the fastest LLM inference API (up to 500 tokens/sec)
      3. Free tier: 14,400 requests/day — more than enough for 50 jobs/day
      4. LLaMA 3.3 70B scores structured JSON very reliably at temperature=0
    """

    def __init__(self):
        self._client = Groq(api_key=settings.groq_api_key)

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(settings.max_retry_attempts),
        wait=wait_exponential(min=2, max=30),
        reraise=True,
    )
    def score(self, job: JobListing, chunks: list[dict]) -> dict[str, Any]:
        chunks_text = "\n---\n".join(
            f"[{c['source'].upper()} | {c['section']} | sim={c['similarity']}]\n{c['text']}"
            for c in chunks
        )
        prompt = SCORE_PROMPT.format(
            cv_chunks   =chunks_text[:4000],
            title       =job.title,
            company     =job.company,
            location    =job.location,
            description =job.description[:2000],
        )
        log_tool_call(log, "groq_llama3_score",
                      {"model": settings.groq_model, "job": f"{job.company} — {job.title}"})

        response = self._client.chat.completions.create(
            model      =settings.groq_model,
            messages   =[{"role": "user", "content": prompt}],
            temperature=0,          # Deterministic — same job = same score
            max_tokens =600,
        )
        raw = response.choices[0].message.content.strip()

        # Strip markdown fences if Groq wraps the JSON
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            log.warning(f"Non-JSON response for {job.title}: {raw[:150]}")
            return {"match_score": 0, "reasons": ["Parse error"], "missing_skills": []}
        return json.loads(m.group())


# ── ReAct Orchestrator ────────────────────────────────────────────

class MatchingEngine:
    """Runs the full ReAct loop across all fetched jobs."""

    def __init__(self):
        self._retriever = CVRetriever()
        self._ranker    = GroqRanker()

    def match_one(self, job: JobListing) -> MatchResult:
        log.info(f"MATCHING: {job.company} — {job.title}")
        try:
            chunks = self._retriever.retrieve(
                f"{job.title}\n{job.company}\n{job.description}"
            )
        except Exception as e:
            log.error(f"Retrieval error for {job.title}: {e}")
            return MatchResult(job=job, match_score=0, reasons=[str(e)], missing_skills=[])

        # ── Step A.1: Similarity Pre-Filter ──────────────────────────
        # WHY: Save Groq tokens. If top similarity is < 0.35, it's highly
        # unlikely to be a good match. Skip the expensive LLM call.
        top_sim = chunks[0]["similarity"] if chunks else 0
        if top_sim < 0.35:
            log.info(f"  SKIPPED — Low similarity ({top_sim:.2f})")
            return MatchResult(
                job=job, match_score=0,
                reasons=[f"Low semantic similarity ({top_sim:.2f})"],
                missing_skills=[],
                retrieved_chunks=[c["text"][:100] for c in chunks],
            )

        try:
            scored = self._ranker.score(job, chunks)
        except Exception as e:
            err_msg = str(e).lower()
            # If we hit the DAILY token limit, re-raise so match_all can stop the loop
            if "rate limit" in err_msg and "tokens per day" in err_msg:
                log.critical("GROQ DAILY TOKEN LIMIT REACHED (TPD). Stopping pipeline.")
                raise e
            
            log.error(f"Scoring error for {job.title}: {e}")
            return MatchResult(
                job=job, match_score=0, reasons=[str(e)], missing_skills=[],
                retrieved_chunks=[c["text"][:100] for c in chunks],
            )

        score   = int(scored.get("match_score", 0))
        reasons = scored.get("reasons", [])
        missing = scored.get("missing_skills", [])
        log_match_score(log, job.title, job.company, score, reasons, missing)
        time.sleep(0.5)  # Polite rate-limiting — Groq free tier: 30 req/min

        return MatchResult(
            job=job, match_score=score, reasons=reasons, missing_skills=missing,
            retrieved_chunks=[c["text"][:150] for c in chunks],
        )

    def match_all(self, jobs: list[JobListing]) -> tuple[list[MatchResult], list[MatchResult]]:
        log.info(f"Matching Engine — {len(jobs)} jobs | threshold={settings.match_threshold}%")
        accepted, rejected = [], []

        for i, job in enumerate(jobs, 1):
            log.info(f"[{i}/{len(jobs)}] {job.title} @ {job.company}")
            try:
                r = self.match_one(job)
                (accepted if r.accepted else rejected).append(r)
                log.info(f"  {'ACCEPTED' if r.accepted else 'REJECTED'} — {r.match_score}%")
            except Exception as e:
                if "tokens per day" in str(e).lower():
                    log.warning(f"Aborting match loop at job {i} due to daily rate limit.")
                    break
                # For other errors, just skip this job
                log.error(f"Failed to match job {i}: {e}")
                continue

        accepted.sort(key=lambda r: r.match_score, reverse=True)
        log.info(f"Done: {len(accepted)} accepted, {len(rejected)} rejected")
        return accepted, rejected

    def collect_upskill_insights(self, rejected: list[MatchResult]) -> list[str]:
        from collections import Counter
        all_missing = [s for r in rejected for s in r.missing_skills]
        return [s for s, _ in Counter(all_missing).most_common(5)] if all_missing else []
