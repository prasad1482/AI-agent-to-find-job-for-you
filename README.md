# PersonaJob AI

> **Zero-cost, self-hosted RAG-powered job alert & outreach automation bot**
> Built by [Duggirala Jnana Satya Prasad](https://github.com/prasad1482) · May 2026

PersonaJob AI runs every morning at **8:00 AM IST** via GitHub Actions, fetches fresh AI/ML job listings from Adzuna and JSearch, semantically matches them against your CV using Gemini Embeddings + ChromaDB, and emails you a formatted report — all at **₹0/month**.

---

## Architecture

```
[ GitHub Actions CRON — 8:00 AM IST daily ]
           |
           v
  [ job_fetcher.py ]  ──►  Adzuna API + JSearch API
           |                (dedup via SeenJobsMemory)
           v
  [ matcher.py ]      ──►  ChromaDB (your CV) + Gemini 2.0 Flash
           |                ReAct: Retrieve → Score → Filter ≥70%
           v
  [ excel_generator.py ] ──► reports/jobs_YYYY-MM-DD.xlsx
           |
           v
  [ email_sender.py ] ──►  Gmail API → Your Inbox
                            (HITL Governor Pattern for outreach drafts)
```

---

## Project Structure

```
personajob-ai/
├── cv_data/
│   ├── prasad_cv.pdf              ← YOUR CV (add this — not in git)
│   └── preference_profile.txt     ← Pre-filled with your profile
├── src/
│   ├── config.py                  ← Centralised Pydantic settings
│   ├── logger.py                  ← Structured observability logging
│   ├── cv_embedder.py             ← Module 1: CV → ChromaDB
│   ├── job_fetcher.py             ← Module 2: Adzuna + JSearch fetch
│   ├── matcher.py                 ← Module 3: RAG + Gemini scoring
│   ├── excel_generator.py         ← Module 4: Formatted .xlsx report
│   ├── email_sender.py            ← Module 5: Gmail API + HITL draft
│   └── main.py                    ← Pipeline orchestrator
├── chroma_db/                     ← Auto-created vector store (not in git)
├── reports/                       ← Auto-created Excel outputs (not in git)
├── logs/                          ← Auto-created pipeline logs (not in git)
├── .github/
│   └── workflows/
│       └── daily_job_alert.yml    ← GitHub Actions CRON scheduler
├── .env.example                   ← Copy to .env and fill in keys
├── requirements.txt
└── README.md
```

---

## One-Time Setup (~37 minutes)

### Step 1 — Get API Keys (10 min)

| Service | Where | Cost |
|---|---|---|
| **Gemini API Key** | [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) | Free |
| **Adzuna App ID + Key** | [developer.adzuna.com](https://developer.adzuna.com/) | Free (1000 calls/mo) |
| **JSearch (RapidAPI)** | [rapidapi.com → JSearch](https://rapidapi.com/letscrape-6bRBa3QguO5/api/jsearch) | Free (200 calls/mo) |

### Step 2 — Gmail API Setup (15 min)

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project (e.g. `personajob-ai`)
3. Enable **Gmail API**: APIs & Services → Enable APIs → search "Gmail API"
4. Create credentials: APIs & Services → Credentials → **Create OAuth 2.0 Client ID**
   - Application type: **Desktop app**
   - Name: `PersonaJob AI`
5. Download the JSON → save as `credentials.json` in the project root
6. Run the auth flow once locally (this creates `token.json`):
   ```bash
   python src/main.py --dry-run --skip-fetch
   # A browser window will open — log in and authorise
   ```

### Step 3 — Local Setup (10 min)

```bash
# Clone the repo
git clone https://github.com/prasad1482/personajob-ai.git
cd personajob-ai

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and fill in all your API keys

# Add your CV
# Place prasad_cv.pdf (or prasad_cv.txt) into cv_data/

# Embed your CV into ChromaDB (run ONCE, re-run if CV changes)
python src/cv_embedder.py
```

### Step 4 — Test Locally (2 min)

```bash
# Dry run with demo jobs (no API calls needed, tests matcher + Excel)
python src/main.py --dry-run --skip-fetch

# Full live test (uses real API keys, but skips email)
python src/main.py --no-email

# Full live test with Gmail draft (HITL mode — review before sending)
python src/main.py --hitl

# Full pipeline (fetches, matches, emails)
python src/main.py
```

### Step 5 — GitHub Actions Setup (5 min)

1. Push your repo to GitHub (the `.gitignore` keeps secrets safe)
2. Go to your repo → **Settings → Secrets and variables → Actions**
3. Add these repository secrets:

| Secret Name | Value |
|---|---|
| `GEMINI_API_KEY` | Your Gemini API key |
| `ADZUNA_APP_ID` | Your Adzuna App ID |
| `ADZUNA_API_KEY` | Your Adzuna API key |
| `JSEARCH_API_KEY` | Your JSearch RapidAPI key |
| `RECIPIENT_EMAIL` | Email that receives alerts |
| `SENDER_EMAIL` | Gmail used to send |
| `GMAIL_TOKEN_B64` | Base64-encoded token.json (see below) |

**Encoding token.json for CI/CD:**
```bash
# Windows (PowerShell)
[Convert]::ToBase64String([IO.File]::ReadAllBytes("token.json")) | clip
# Paste the clipboard contents into the GMAIL_TOKEN_B64 secret

# macOS/Linux
base64 -i token.json | pbcopy
```

4. Done! The pipeline runs automatically at **8:00 AM IST** every day.
   You can also trigger it manually: Actions tab → "PersonaJob AI — Daily Job Alert" → Run workflow.

---

## CLI Reference

```bash
python src/main.py [OPTIONS]

Options:
  --dry-run       Fetch + match, but skip email and memory update
  --skip-fetch    Use demo jobs instead of real API calls (for testing)
  --no-email      Run full pipeline but skip email delivery
  --hitl          Create Gmail DRAFT instead of auto-sending (Governor Pattern)
  --threshold N   Override match threshold (default: 70)
```

---

## Key Design Decisions

### ReAct Pattern (matcher.py)
Each job goes through a **Reason → Act → Reason → Act** loop:
1. **REASON**: What skills are needed for this job?
2. **ACT**: Retrieve top-5 CV chunks from ChromaDB
3. **REASON**: How well does my profile fit?
4. **ACT**: Gemini 2.0 Flash returns structured JSON score

### HITL Governor Pattern (email_sender.py)
Daily report emails are sent automatically. But any **outreach feature** (auto-generated cover letters, LinkedIn messages) will use `hitl_mode=True` — creating a **Gmail draft** that you must manually review and send. No AI sends unsolicited messages on your behalf.

### Long-Term Memory (job_fetcher.py → SeenJobsMemory)
Every processed job URL is hashed and stored in a separate ChromaDB collection. On each daily run, already-seen jobs are filtered out before matching — preventing duplicate notifications across weeks/months.

### Observability (logger.py)
Every tool call logs: which agent called which tool, the input parameters, and the result. Match decisions log: job title, company, score, reasons, and missing skills. Logs are stored in `logs/personajob_YYYY-MM-DD.log` and uploaded as GitHub Actions artifacts.

---

## Sample Email Output

**Subject:** `PersonaJob AI — 5 AI/ML jobs matched today (2026-05-12)`

The email contains:
- Stats banner: total matched, average score, run date
- Top 3 job cards with match %, reasons, and Apply button
- Upskill nudge: skills appearing in near-miss roles (e.g., "Kubernetes, AWS SageMaker")
- Full Excel report attached (`.xlsx`)

---

## Cost Breakdown

| Service | Free Tier | Daily Usage | Cost |
|---|---|---|---|
| Gemini 2.0 Flash | 1,500 req/day | ~50 req | ₹0 |
| Gemini Embeddings | 1,500 req/day | ~50 req | ₹0 |
| Adzuna API | 1,000 calls/month | ~30 calls | ₹0 |
| JSearch (RapidAPI) | 200 calls/month | ~10 calls | ₹0 |
| Gmail API | 500 emails/day | 1 email | ₹0 |
| GitHub Actions | 2,000 min/month | ~5 min/day | ₹0 |
| ChromaDB | Unlimited (local) | Local only | ₹0 |
| **TOTAL** | | | **₹0 / month** |

---

## Future Extensions

| Feature | Description | Effort |
|---|---|---|
| Cover Letter Generator | RAG-generated tailored cover letters per job | Low |
| LinkedIn Auto-Apply | Auto-fill Easy Apply (HITL review required) | High |
| Telegram Bot | Instant alerts via Telegram | Low |
| Dashboard UI | Web app to track applied/shortlisted jobs | Medium |
| Upskill Tracker | Weekly summary of skills in near-miss jobs | Medium |

---

*Built with Python · LangChain · ChromaDB · Gemini 2.0 Flash · GitHub Actions*
