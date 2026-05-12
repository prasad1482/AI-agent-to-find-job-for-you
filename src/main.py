"""
main.py — Pipeline Orchestrator

Runs the complete PersonaJob AI daily pipeline:
  1. Fetch new AI/ML jobs (Adzuna + JSearch)
  2. Match each job against CV using RAG + Gemini 2.0 Flash
  3. Generate formatted Excel report
  4. Send Gmail notification (or create draft in HITL mode)
  5. Update long-term memory (mark processed jobs as seen)

CLI flags:
  --dry-run       Fetch + match but do NOT send email or update memory
  --skip-fetch    Use a cached job list (for testing the matcher)
  --no-email      Run full pipeline but skip the email step
  --hitl          Create Gmail draft instead of auto-sending (Governor Pattern)
  --threshold N   Override match threshold (0-100)
"""
from __future__ import annotations

import argparse
import sys
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import get_settings
from logger import get_logger

log = get_logger("main")
settings = get_settings()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PersonaJob AI — Daily Pipeline")
    p.add_argument("--dry-run",    action="store_true", help="Fetch + match, skip email + memory update")
    p.add_argument("--skip-fetch", action="store_true", help="Skip API fetch; use cached jobs for testing")
    p.add_argument("--no-email",   action="store_true", help="Run pipeline but skip email delivery")
    p.add_argument("--hitl",       action="store_true", help="HITL mode: create Gmail draft instead of sending")
    p.add_argument("--threshold",  type=int, default=None, help="Override match threshold (0–100)")
    return p.parse_args()


def run_pipeline(args: argparse.Namespace) -> int:
    """
    Execute the full pipeline. Returns exit code (0=success, 1=error).
    """
    start_time = datetime.now()
    log.info("=" * 65)
    log.info("PersonaJob AI — Daily Pipeline Starting")
    log.info(f"Run time: {start_time.strftime('%Y-%m-%d %H:%M:%S IST')}")
    log.info(f"Mode: {'DRY RUN' if args.dry_run else 'LIVE'} | "
             f"HITL: {'ON' if args.hitl else 'OFF'} | "
             f"Email: {'SKIP' if args.no_email else 'ON'}")
    log.info("=" * 65)

    # Override threshold if provided
    if args.threshold is not None:
        settings.__dict__["match_threshold"] = args.threshold
        log.info(f"Threshold overridden: {args.threshold}%")

    # ── Step 1: Fetch jobs ────────────────────────────────────────
    from job_fetcher import SeenJobsMemory, fetch_new_jobs

    memory = SeenJobsMemory()

    if args.skip_fetch:
        log.info("SKIP-FETCH mode: using demo jobs for testing")
        from job_fetcher import JobListing
        jobs = [
            JobListing("test1", "ML Engineer", "Sarvam AI", "Bangalore/Remote",
                       "Build LLM pipelines with LangChain, RAG, and Gemini. Python expert needed.",
                       "https://example.com/1", datetime.now().strftime("%Y-%m-%d"), "demo"),
            JobListing("test2", "LLM Engineer", "Krutrim", "Hyderabad",
                       "Indic language model fine-tuning, PyTorch, Transformers, RLHF.",
                       "https://example.com/2", datetime.now().strftime("%Y-%m-%d"), "demo"),
            JobListing("test3", "AI Engineer", "Fractal Analytics", "Remote",
                       "FastAPI, ML model deployment, Docker, AWS SageMaker, Python.",
                       "https://example.com/3", datetime.now().strftime("%Y-%m-%d"), "demo"),
        ]
    else:
        try:
            jobs = fetch_new_jobs(memory)
        except Exception as e:
            log.error(f"Job fetching failed: {e}")
            log.debug(traceback.format_exc())
            return 1

    if not jobs:
        log.info("No new jobs found today. Pipeline complete — nothing to report.")
        return 0

    log.info(f"Step 1 complete: {len(jobs)} new jobs to process")

    # ── Step 2: Match jobs ────────────────────────────────────────
    from matcher import MatchingEngine

    try:
        engine = MatchingEngine()
        accepted, rejected = engine.match_all(jobs)
        upskill_tips = engine.collect_upskill_insights(rejected)
    except Exception as e:
        log.error(f"Matching engine failed: {e}")
        log.debug(traceback.format_exc())
        return 1

    log.info(f"Step 2 complete: {len(accepted)} jobs above {settings.match_threshold}% threshold")

    if not accepted:
        log.info("No jobs met the match threshold today. No report generated.")
        # Still update memory so we don't reprocess these jobs tomorrow
        if not args.dry_run:
            memory.mark_seen_bulk(jobs)
        return 0

    # ── Step 3: Generate Excel report ────────────────────────────
    from excel_generator import generate_excel_report

    try:
        excel_path = generate_excel_report(accepted, upskill_tips)
        log.info(f"Step 3 complete: Excel report → {excel_path}")
    except Exception as e:
        log.error(f"Excel generation failed: {e}")
        log.debug(traceback.format_exc())
        excel_path = None  # Continue — email without attachment

    # ── Step 4: Send email ────────────────────────────────────────
    if not args.no_email and not args.dry_run:
        from email_sender import send_alert_email
        try:
            success = send_alert_email(
                results=accepted,
                excel_path=excel_path,
                upskill_skills=upskill_tips,
                hitl_mode=args.hitl,
            )
            if success:
                log.info(f"Step 4 complete: {'Draft created (HITL)' if args.hitl else 'Email sent'}")
            else:
                log.warning("Step 4: Email delivery returned failure")
        except Exception as e:
            log.error(f"Email step failed: {e}")
            log.debug(traceback.format_exc())
    elif args.dry_run:
        log.info("Step 4 SKIPPED (dry-run mode)")
    else:
        log.info("Step 4 SKIPPED (--no-email flag)")

    # ── Step 5: Update long-term memory ──────────────────────────
    if not args.dry_run:
        all_processed = [r.job for r in accepted] + [r.job for r in rejected]
        memory.mark_seen_bulk(all_processed)
        log.info(f"Step 5 complete: {len(all_processed)} jobs marked as seen in long-term memory")
    else:
        log.info("Step 5 SKIPPED (dry-run mode — memory not updated)")

    # ── Pipeline summary ──────────────────────────────────────────
    elapsed = (datetime.now() - start_time).seconds
    log.info("=" * 65)
    log.info("Pipeline Summary")
    log.info(f"  Jobs fetched:   {len(jobs)}")
    log.info(f"  Jobs matched:   {len(accepted)} (>= {settings.match_threshold}%)")
    log.info(f"  Jobs rejected:  {len(rejected)}")
    log.info(f"  Upskill tips:   {', '.join(upskill_tips) if upskill_tips else 'None'}")
    log.info(f"  Elapsed time:   {elapsed}s")
    log.info("=" * 65)

    if accepted:
        log.info("Top matches:")
        for r in accepted[:3]:
            log.info(f"  {r.match_score}%  {r.job.company} — {r.job.title}")

    return 0


if __name__ == "__main__":
    args = parse_args()
    exit_code = run_pipeline(args)
    sys.exit(exit_code)
