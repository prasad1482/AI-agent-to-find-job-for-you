"""
logger.py
══════════
Structured observability logger for PersonaJob AI.

Every log line captures:
  • timestamp
  • log level
  • module/agent name
  • event message
  • optional structured metadata (tool invoked, reasoning, scores)

Uses Loguru + Rich for beautiful local output and JSON-serialisable
structured records for GitHub Actions log viewer.
"""

from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

from loguru import logger as _loguru_logger

# ── Log file path ─────────────────────────────────────────────────
LOGS_DIR = Path(__file__).parent.parent / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

TODAY = datetime.now().strftime("%Y-%m-%d")
LOG_FILE = LOGS_DIR / f"personajob_{TODAY}.log"

# ── Remove default Loguru sink ────────────────────────────────────
_loguru_logger.remove()

# ── Console sink (coloured, human-readable) ───────────────────────
_loguru_logger.add(
    sys.stderr,
    level="INFO",
    colorize=True,
    format=(
        "<green>{time:HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{extra[agent]: <18}</cyan> | "
        "{message}"
    ),
)

# ── File sink (JSON-structured for audit trail) ───────────────────
_loguru_logger.add(
    str(LOG_FILE),
    level="DEBUG",
    rotation="10 MB",
    retention="14 days",
    serialize=True,          # JSON lines format
    enqueue=True,            # Thread-safe
)


def get_logger(agent_name: str):
    """
    Return a Loguru logger bound to a specific agent/module name.
    
    Usage:
        log = get_logger("matcher")
        log.info("Scoring job", job_title="ML Engineer", score=87)
    
    Observability contract:
        Every tool invocation MUST log:
          1. Which agent called which tool
          2. The reasoning / prompt used
          3. The result / score returned
    """
    return _loguru_logger.bind(agent=agent_name)


def log_tool_call(log, tool_name: str, inputs: dict, result: str | dict | None = None):
    """
    Standardised log for every agent tool invocation.
    Satisfies the observability requirement: 'log which agent invoked
    which tool and the reasoning behind each match score.'
    """
    log.debug(
        f"TOOL_CALL → {tool_name}",
        tool=tool_name,
        inputs=str(inputs)[:500],
        result=str(result)[:500] if result else None,
    )


def log_match_score(log, job_title: str, company: str, score: int, reasons: list[str], missing: list[str]):
    """
    Dedicated structured log for every match score decision.
    Provides full traceability for why a job was accepted or rejected.
    """
    decision = "ACCEPTED" if score >= 70 else "REJECTED"
    log.info(
        f"MATCH [{decision}] {company} — {job_title} → {score}%",
        job_title=job_title,
        company=company,
        match_score=score,
        decision=decision,
        reasons=reasons,
        missing_skills=missing,
    )
