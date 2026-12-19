# Daily AI Briefing (GitHub Actions)

Runs every day at **7:00 PM IST** (`30 13 * * *` UTC) in GitHub Actions — **your laptop does not need to be on**.

It uses the **Gemini API** (`google-genai` SDK) with **agentic Tavily web search** (100% free tier, no credit card — Gemini itself decides what queries to run, up to 8 searches/day) or falls back to Google Search grounding if `TAVILY_API_KEY` is omitted. It deduplicates against your last 3 saved digests, archives `digests/YYYY-MM-DD.md` in the repo, and emails you a formatted HTML digest via Gmail SMTP.

## What It Covers
- Top Headlines (TL;DR)
- New AI Technologies, Releases & Features
- DevOps & AI Infrastructure
- AI Engineering & AI-DLC
- AI Software Factories & Agentic Workflows
- Notable AI People & Perspectives
- Worth Trying / Actionable Takeaway

## Setup Steps

### 1. Create a private GitHub repository and push these files
```bash
git init
git add .
git commit -m "feat: add daily AI briefing workflow"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

### 2. Add GitHub Actions Secrets
Go to your repo → **Settings → Secrets and variables → Actions → New repository secret** and add:

| Secret Name | Value |
| --- | --- |
| `GEMINI_API_KEY` | Your free API key from [Google AI Studio](https://aistudio.google.com/api-keys) |
| `TAVILY_API_KEY` | Your free API key from [Tavily](https://app.tavily.com/home) (1,000 searches/month free, no card) |
| `GMAIL_ADDRESS` | Your Gmail address (sender, and default recipient) |
| `GMAIL_APP_PASSWORD` | A 16-character [Google App Password](https://myaccount.google.com/apppasswords) (requires 2-Step Verification; do **not** use your normal Gmail password) |
| `RECIPIENT_EMAIL` | *(Optional)* A different inbox to receive the briefing |

> **Note on Google Search Grounding:** Check your Google AI Studio project quota/tier to confirm programmatic Google Search grounding is enabled for your key.

*(Optional)* Under **Variables**, you can add `GEMINI_MODEL` to override the default (`gemini-3.5-flash-lite`).

### 3. Test it right away
Go to **Actions → Daily AI Briefing → Run workflow** and click **Run workflow**.
- Choose `dry_run = true` if you want to verify Gemini search & repo archiving before configuring Gmail.
- Leave `dry_run = false` to also test email delivery.

### Notes
- GitHub Actions scheduled cron runs can occasionally be delayed by a few minutes during peak load.
- If a scheduled repo stays inactive for 60 days without commits, GitHub disables cron workflows automatically — because this workflow commits daily digests to `digests/`, it stays active automatically.
