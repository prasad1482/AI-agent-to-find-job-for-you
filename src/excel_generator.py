"""
excel_generator.py — Module 4: Excel Report Builder

Generates a professionally formatted .xlsx report for all matched jobs.

Features:
  - Colour-coded match scores  (green ≥90%, yellow 70-89%)
  - Frozen header row + alternating row shading
  - Clickable hyperlinked Apply URLs
  - Auto-fitted column widths
  - Summary statistics sheet
  - Named: reports/jobs_YYYY-MM-DD.xlsx
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import openpyxl
from openpyxl.styles import (
    Alignment, Border, Font, GradientFill,
    PatternFill, Side,
)
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.hyperlink import Hyperlink

sys.path.insert(0, str(Path(__file__).parent))
from config import REPORTS_DIR, get_settings
from logger import get_logger

log = get_logger("excel_generator")
settings = get_settings()

# ── Colour palette ────────────────────────────────────────────────
CLR_HEADER_BG   = "1E293B"   # Dark slate
CLR_HEADER_FG   = "F8FAFC"   # Near-white
CLR_GREEN_BG    = "D1FAE5"   # ≥90%
CLR_GREEN_FG    = "065F46"
CLR_YELLOW_BG   = "FEF3C7"   # 70-89%
CLR_YELLOW_FG   = "92400E"
CLR_ROW_ALT     = "F1F5F9"   # Alternating row
CLR_ROW_NORM    = "FFFFFF"
CLR_ACCENT      = "6366F1"   # Indigo accent for hyperlinks


def _fill(hex_colour: str) -> PatternFill:
    return PatternFill(start_color=hex_colour, end_color=hex_colour, fill_type="solid")


def _thin_border() -> Border:
    s = Side(style="thin", color="CBD5E1")
    return Border(left=s, right=s, top=s, bottom=s)


# ── Column definitions ────────────────────────────────────────────
COLUMNS = [
    ("#",          6),
    ("Job Title",  32),
    ("Company",    22),
    ("Location",   22),
    ("Match %",    11),
    ("Source",     10),
    ("Salary",     16),
    ("Posted",     13),
    ("Apply Link", 40),
]


def _write_header(ws) -> None:
    """Write the styled header row."""
    header_font   = Font(name="Calibri", bold=True, color=CLR_HEADER_FG, size=11)
    header_fill   = _fill(CLR_HEADER_BG)
    header_align  = Alignment(horizontal="center", vertical="center", wrap_text=False)

    for col_idx, (col_name, _) in enumerate(COLUMNS, 1):
        cell = ws.cell(row=1, column=col_idx, value=col_name)
        cell.font      = header_font
        cell.fill      = header_fill
        cell.alignment = header_align
        cell.border    = _thin_border()

    ws.row_dimensions[1].height = 28
    ws.freeze_panes = "A2"   # Freeze header


def _score_style(score: int) -> tuple[PatternFill, Font]:
    """Return fill + font for a match score cell."""
    if score >= 90:
        return _fill(CLR_GREEN_BG), Font(name="Calibri", bold=True, color=CLR_GREEN_FG, size=11)
    return _fill(CLR_YELLOW_BG), Font(name="Calibri", bold=True, color=CLR_YELLOW_FG, size=11)


def _write_data_rows(ws, results) -> None:
    """Write one row per matched job."""
    # results: list of MatchResult — duck-typed, no import needed

    std_font   = Font(name="Calibri", size=10)
    std_align  = Alignment(vertical="center", wrap_text=False)
    link_font  = Font(name="Calibri", size=10, color=CLR_ACCENT, underline="single")

    for row_num, result in enumerate(results, 2):  # data starts at row 2
        job   = result.job
        score = result.match_score

        row_fill = _fill(CLR_ROW_ALT if row_num % 2 == 0 else CLR_ROW_NORM)

        def _cell(col_idx, value):
            c = ws.cell(row=row_num, column=col_idx, value=value)
            c.font      = std_font
            c.fill      = row_fill
            c.alignment = std_align
            c.border    = _thin_border()
            return c

        _cell(1, row_num - 1)                        # #
        _cell(2, job.title)                           # Job Title
        _cell(3, job.company)                         # Company
        _cell(4, job.location)                        # Location

        # Match % — colour coded
        score_cell = ws.cell(row=row_num, column=5, value=f"{score}%")
        sfill, sfont = _score_style(score)
        score_cell.fill      = sfill
        score_cell.font      = sfont
        score_cell.alignment = Alignment(horizontal="center", vertical="center")
        score_cell.border    = _thin_border()

        _cell(6, job.source.capitalize())            # Source

        # Salary
        if job.salary_min and job.salary_max:
            salary_str = f"₹{job.salary_min/100000:.1f}L – ₹{job.salary_max/100000:.1f}L"
        elif job.salary_min:
            salary_str = f"₹{job.salary_min/100000:.1f}L+"
        else:
            salary_str = "Not disclosed"
        _cell(7, salary_str)

        _cell(8, job.posted_date or "Today")         # Posted date

        # Apply link — hyperlinked
        link_cell = ws.cell(row=row_num, column=9, value="Apply Now →")
        link_cell.hyperlink  = job.apply_url
        link_cell.font       = link_font
        link_cell.fill       = row_fill
        link_cell.alignment  = std_align
        link_cell.border     = _thin_border()

        ws.row_dimensions[row_num].height = 20


def _auto_fit_columns(ws) -> None:
    """Set column widths from COLUMNS definition."""
    for col_idx, (_, width) in enumerate(COLUMNS, 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = width


def _write_summary_sheet(wb, results, upskill_skills: list[str], run_date: str) -> None:
    """Add a Summary statistics sheet."""
    ws = wb.create_sheet(title="Summary")
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 25

    title_font  = Font(name="Calibri", bold=True, size=14, color=CLR_HEADER_BG)
    label_font  = Font(name="Calibri", bold=True, size=11, color="374151")
    value_font  = Font(name="Calibri", size=11)

    rows = [
        ("PersonaJob AI — Daily Summary", ""),
        (f"Run Date: {run_date}", ""),
        ("", ""),
        ("Total Jobs Matched",          len(results)),
        ("Average Match Score",
         f"{sum(r.match_score for r in results) / len(results):.1f}%" if results else "N/A"),
        ("Highest Score",
         f"{max(r.match_score for r in results)}%" if results else "N/A"),
        ("Remote Jobs",
         sum(1 for r in results if "remote" in r.job.location.lower())),
        ("", ""),
        ("Top Skills to Upskill", ", ".join(upskill_skills) if upskill_skills else "None"),
    ]

    for i, (label, value) in enumerate(rows, 1):
        ws.cell(row=i, column=1, value=label).font = title_font if i == 1 else label_font
        ws.cell(row=i, column=2, value=value).font = value_font
        ws.row_dimensions[i].height = 22

    # Top 5 matches table
    if results:
        ws.cell(row=11, column=1, value="Top 5 Matches").font = Font(
            name="Calibri", bold=True, size=11, color=CLR_HEADER_BG)
        for j, r in enumerate(results[:5], 12):
            ws.cell(row=j, column=1, value=f"{r.job.company} — {r.job.title}").font = value_font
            ws.cell(row=j, column=2, value=f"{r.match_score}%").font = Font(
                name="Calibri", bold=True, size=11,
                color=CLR_GREEN_FG if r.match_score >= 90 else CLR_YELLOW_FG)


def generate_excel_report(results, upskill_skills: list[str] | None = None) -> Path:
    """
    Main entry point. Takes a list of MatchResult objects,
    writes a formatted Excel report, and returns the file path.
    """
    # results: list of MatchResult — duck-typed, accepts any object with .job and .match_score
    run_date = datetime.now().strftime("%Y-%m-%d")
    filename = f"jobs_{run_date}.xlsx"
    filepath = REPORTS_DIR / filename

    log.info(f"Generating Excel report: {filename} ({len(results)} matched jobs)")

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Matched Jobs"
    ws.sheet_view.showGridLines = False

    _write_header(ws)
    _write_data_rows(ws, results)
    _auto_fit_columns(ws)
    _write_summary_sheet(wb, results, upskill_skills or [], run_date)

    wb.save(str(filepath))
    log.info(f"Excel report saved: {filepath}")
    return filepath


# ── Smoke test (no API keys, no heavy ML imports) ──────────────────
if __name__ == "__main__":
    from dataclasses import dataclass, field as dc_field
    from job_fetcher import JobListing

    # Minimal stub — avoids importing matcher (which pulls sentence-transformers)
    @dataclass
    class _StubResult:
        job:             object
        match_score:     int
        reasons:         list
        missing_skills:  list
        retrieved_chunks: list = dc_field(default_factory=list)
        accepted:        bool  = True

    dummy_jobs = [
        JobListing("id1", "ML Engineer", "Sarvam AI", "Bangalore/Remote",
                   "Build LLM pipelines with LangChain and RAG.",
                   "https://sarvam.ai/careers/1", "2026-05-12", "adzuna",
                   salary_min=1200000, salary_max=1800000),
        JobListing("id2", "LLM Engineer", "Krutrim", "Hyderabad",
                   "Indic language model fine-tuning with PyTorch.",
                   "https://krutrim.com/careers/2", "2026-05-12", "jsearch"),
        JobListing("id3", "AI Engineer", "Fractal Analytics", "Remote",
                   "FastAPI, ML model deployment, Docker.",
                   "https://fractal.ai/careers/3", "2026-05-11", "adzuna",
                   salary_min=800000),
    ]
    results = [
        _StubResult(dummy_jobs[0], 92, ["Strong LangChain", "RAG experience"], []),
        _StubResult(dummy_jobs[1], 87, ["Python proficiency", "GenAI background"], ["Indic NLP"]),
        _StubResult(dummy_jobs[2], 74, ["FastAPI skills", "Python backend"], ["Docker", "AWS"]),
    ]
    path = generate_excel_report(results, ["Kubernetes", "AWS SageMaker", "MLflow"])
    print(f"Demo Excel created: {path}")
