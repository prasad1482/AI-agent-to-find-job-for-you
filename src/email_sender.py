"""
email_sender.py — Module 5: Gmail API Notification Sender

Sends the daily PersonaJob AI alert email via Gmail API (OAuth2).

Features:
  - Rich HTML email with job cards, stats banner, and upskill nudge
  - Excel report attached automatically
  - Human-in-the-Loop (HITL) "Governor Pattern":
      When HITL mode is ON (default for outreach), a DRAFT is created
      in Gmail instead of auto-sending — the user reviews and sends manually.
      For daily alerts (report-only mode), HITL is OFF and email is sent directly.
  - Supports both local OAuth (token.json) and CI/CD (Base64 env var)
"""
from __future__ import annotations

import base64
import json
import os
import sys
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

sys.path.insert(0, str(Path(__file__).parent))
from config import PROJECT_ROOT, get_settings
from logger import get_logger, log_tool_call

log = get_logger("email_sender")
settings = get_settings()

SCOPES = [
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/gmail.compose",  # needed for drafts (HITL)
]
TOKEN_PATH       = PROJECT_ROOT / "token.json"
CREDENTIALS_PATH = PROJECT_ROOT / "credentials.json"


# ── Gmail auth ────────────────────────────────────────────────────

def _get_gmail_service():
    """
    Authenticate with Gmail API.
    Priority order:
      1. GMAIL_TOKEN_B64 env var (GitHub Actions CI)
      2. token.json file (local interactive OAuth)
      3. credentials.json → browser OAuth flow (first-time setup)
    """
    creds = None

    # CI/CD: token from Base64 env var
    token_b64 = settings.gmail_token_b64
    if token_b64:
        log.info("Gmail auth: using GMAIL_TOKEN_B64 (CI/CD mode)")
        token_data = json.loads(base64.b64decode(token_b64).decode())
        creds = Credentials.from_authorized_user_info(token_data, SCOPES)

    # Local: load from token.json
    elif TOKEN_PATH.exists():
        log.info("Gmail auth: loading token.json")
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

    # Refresh if expired
    if creds and creds.expired and creds.refresh_token:
        log.info("Gmail token expired — refreshing")
        creds.refresh(Request())
        if TOKEN_PATH.parent.exists():
            TOKEN_PATH.write_text(creds.to_json())

    # First-time: run browser OAuth flow
    if not creds or not creds.valid:
        if not CREDENTIALS_PATH.exists():
            raise FileNotFoundError(
                "credentials.json not found. Download it from Google Cloud Console → "
                "APIs & Services → Credentials → OAuth 2.0 Client ID (Desktop app)."
            )
        log.info("Gmail auth: launching browser OAuth flow (one-time setup)")
        flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_PATH), SCOPES)
        creds = flow.run_local_server(port=0)
        TOKEN_PATH.write_text(creds.to_json())
        log.info(f"Gmail token saved to {TOKEN_PATH}")

    log_tool_call(log, "gmail_auth", {"method": "oauth2", "valid": creds.valid})
    return build("gmail", "v1", credentials=creds)


# ── HTML email template ───────────────────────────────────────────

def _build_html(results, upskill_skills: list[str], run_date: str) -> str:
    """Build the rich HTML email body."""
    top3 = results[:3]
    total = len(results)
    avg_score = sum(r.match_score for r in results) // total if results else 0

    # Job cards HTML
    cards_html = ""
    for r in top3:
        score_color = "#065F46" if r.match_score >= 90 else "#92400E"
        score_bg    = "#D1FAE5" if r.match_score >= 90 else "#FEF3C7"
        reasons_html = "".join(f"<li>{reason}</li>" for reason in r.reasons[:2])
        cards_html += f"""
        <div style="background:#ffffff;border:1px solid #E2E8F0;border-radius:12px;
                    padding:20px;margin-bottom:16px;box-shadow:0 1px 4px rgba(0,0,0,0.06);">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;">
            <div>
              <div style="font-size:16px;font-weight:700;color:#1E293B;">{r.job.title}</div>
              <div style="font-size:14px;color:#64748B;margin-top:2px;">
                {r.job.company} &nbsp;·&nbsp; {r.job.location}
              </div>
            </div>
            <div style="background:{score_bg};color:{score_color};font-weight:700;
                        font-size:15px;padding:6px 14px;border-radius:20px;white-space:nowrap;">
              {r.match_score}% match
            </div>
          </div>
          <ul style="margin:12px 0 12px 18px;color:#475569;font-size:13px;">
            {reasons_html}
          </ul>
          <a href="{r.job.apply_url}"
             style="display:inline-block;background:#6366F1;color:#fff;text-decoration:none;
                    padding:8px 20px;border-radius:8px;font-size:13px;font-weight:600;">
            Apply Now →
          </a>
        </div>"""

    # Upskill section
    upskill_html = ""
    if upskill_skills:
        skills_list = ", ".join(f"<strong>{s}</strong>" for s in upskill_skills)
        upskill_html = f"""
        <div style="background:#EFF6FF;border-left:4px solid #3B82F6;
                    border-radius:8px;padding:16px;margin-top:24px;">
          <div style="font-size:13px;font-weight:700;color:#1D4ED8;margin-bottom:6px;">
            Skills to Upskill — appearing in near-miss roles today
          </div>
          <div style="font-size:13px;color:#374151;">{skills_list}</div>
        </div>"""

    return f"""
<!DOCTYPE html>
<html>
<head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
</head>
<body style="margin:0;padding:0;background:#F8FAFC;font-family:'Segoe UI',Arial,sans-serif;">
  <div style="max-width:620px;margin:32px auto;background:#F8FAFC;">

    <!-- Header -->
    <div style="background:linear-gradient(135deg,#1E293B 0%,#334155 100%);
                border-radius:16px 16px 0 0;padding:32px 32px 24px;">
      <div style="font-size:22px;font-weight:800;color:#F8FAFC;letter-spacing:-0.5px;">
        PersonaJob AI
      </div>
      <div style="font-size:13px;color:#94A3B8;margin-top:4px;">Daily AI/ML Job Alert</div>
    </div>

    <!-- Stats banner -->
    <div style="background:#6366F1;padding:20px 32px;display:flex;gap:32px;">
      <div style="text-align:center;">
        <div style="font-size:28px;font-weight:800;color:#fff;">{total}</div>
        <div style="font-size:12px;color:#C7D2FE;">Jobs Matched</div>
      </div>
      <div style="text-align:center;">
        <div style="font-size:28px;font-weight:800;color:#fff;">{avg_score}%</div>
        <div style="font-size:12px;color:#C7D2FE;">Avg Match Score</div>
      </div>
      <div style="text-align:center;">
        <div style="font-size:28px;font-weight:800;color:#fff;">{run_date}</div>
        <div style="font-size:12px;color:#C7D2FE;">Run Date</div>
      </div>
    </div>

    <!-- Body -->
    <div style="background:#fff;border-radius:0 0 16px 16px;padding:32px;">
      <p style="color:#1E293B;font-size:15px;margin-top:0;">
        Hi <strong>Prasad</strong>,<br><br>
        PersonaJob AI scanned AI/ML job portals today and found
        <strong style="color:#6366F1;">{total} jobs</strong> above
        {settings.match_threshold}% match with your CV. 
        The full Excel report is attached.
      </p>

      <div style="font-size:14px;font-weight:700;color:#1E293B;margin:24px 0 12px;">
        Top Matches Today
      </div>
      {cards_html}
      {upskill_html}

      <!-- Footer -->
      <div style="margin-top:32px;padding-top:20px;border-top:1px solid #E2E8F0;
                  font-size:12px;color:#94A3B8;text-align:center;">
        PersonaJob AI &nbsp;·&nbsp; Built by Duggirala Jnana Satya Prasad &nbsp;·&nbsp;
        <a href="https://github.com/prasad1482" style="color:#6366F1;">github.com/prasad1482</a>
      </div>
    </div>
  </div>
</body>
</html>"""


# ── HITL Governor Pattern ─────────────────────────────────────────

def _create_raw_message(to: str, subject: str, html_body: str,
                        attachment_path: Path | None = None) -> dict:
    """Build a base64-encoded Gmail API message object."""
    msg = MIMEMultipart("mixed")
    msg["To"]      = to
    msg["From"]    = settings.sender_email
    msg["Subject"] = subject

    msg.attach(MIMEText(html_body, "html", "utf-8"))

    if attachment_path and attachment_path.exists():
        with open(attachment_path, "rb") as f:
            attachment = MIMEApplication(f.read(), _subtype="xlsx")
            attachment.add_header(
                "Content-Disposition", "attachment",
                filename=attachment_path.name,
            )
            msg.attach(attachment)
        log.info(f"Excel attachment added: {attachment_path.name}")

    raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
    return {"raw": raw}


def send_alert_email(
    results,
    excel_path: Path | None = None,
    upskill_skills: list[str] | None = None,
    hitl_mode: bool = False,
) -> bool:
    """
    Send (or draft) the daily alert email.

    Governor Pattern (HITL):
      hitl_mode=False (default) → email is SENT immediately (safe for daily reports)
      hitl_mode=True            → email is saved as GMAIL DRAFT for human review
                                  (required for any auto-outreach / cover-letter features)

    Returns True on success, False on failure.
    """
    if not results:
        log.info("No matched jobs — skipping email")
        return False

    from datetime import datetime
    run_date = datetime.now().strftime("%Y-%m-%d")
    total    = len(results)

    subject = f"PersonaJob AI — {total} AI/ML job{'s' if total != 1 else ''} matched today ({run_date})"
    html    = _build_html(results, upskill_skills or [], run_date)
    message = _create_raw_message(settings.recipient_email, subject, html, excel_path)

    log_tool_call(log, "gmail_api", {
        "mode": "DRAFT (HITL)" if hitl_mode else "SEND",
        "to": settings.recipient_email,
        "jobs": total,
    })

    try:
        service = _get_gmail_service()

        if hitl_mode:
            # ── HITL Governor: create draft, do NOT send ──────────
            log.info("HITL Governor Pattern ACTIVE — creating Gmail draft for human review")
            draft = service.users().drafts().create(
                userId="me", body={"message": message}
            ).execute()
            log.info(f"Draft created (id={draft['id']}) — open Gmail to review and send manually")
            print(f"\n[HITL] Email draft created in Gmail. Draft ID: {draft['id']}")
            print("[HITL] Open Gmail, review the draft, and click Send when ready.\n")
        else:
            # ── Auto-send for daily report emails ─────────────────
            sent = service.users().messages().send(
                userId="me", body=message
            ).execute()
            log.info(f"Email sent successfully (id={sent['id']}) to {settings.recipient_email}")
            print(f"\nEmail sent to {settings.recipient_email} (message id: {sent['id']})\n")

        return True

    except HttpError as e:
        log.error(f"Gmail API error: {e}")
        return False
    except Exception as e:
        log.error(f"Email sending failed: {e}")
        return False
