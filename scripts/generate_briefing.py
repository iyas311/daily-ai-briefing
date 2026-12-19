"""Generate a daily AI briefing using Gemini Google Search grounding and email it."""

from __future__ import annotations

import datetime as dt
import os
import smtplib
import ssl
import sys
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import markdown
from google import genai
from google.genai import types

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")
DIGESTS_DIR = Path("digests")
MAX_PREVIOUS_DIGESTS = 3
MAX_PREVIOUS_CHARS = 6000


def load_recent_digests(current_date: str) -> str:
    """Return snippets of recent briefings so the model avoids repeating stories."""
    if not DIGESTS_DIR.exists():
        return ""

    files = sorted(
        (p for p in DIGESTS_DIR.glob("*.md") if p.stem != current_date),
        reverse=True,
    )[:MAX_PREVIOUS_DIGESTS]

    if not files:
        return ""

    sections: list[str] = []
    remaining = MAX_PREVIOUS_CHARS
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        snippet = text[: min(len(text), max(remaining, 0))]
        if not snippet:
            break
        sections.append(f"### Previous Briefing: {path.stem}\n{snippet}")
        remaining -= len(snippet)
        if remaining <= 0:
            break

    return "\n\n".join(sections)


def build_prompt(today_str: str, previous_context: str) -> str:
    dedup_block = ""
    if previous_context:
        dedup_block = f"""
### Already Covered Recently (Do NOT repeat unless there is a major new update)
{previous_context}
"""

    return f"""You are an expert AI & DevOps technology analyst preparing a concise, high-signal daily briefing for **{today_str} (IST)**.

Use live **Google Search** to research the **latest news, launches, features, articles, tools, and notable people from the past 24-48 hours** (prioritize verified, fresh items with direct links).

Cover these exact sections in Markdown:
1. **Top Headlines (TL;DR)** — 3-5 bullet takeaways explaining what matters most today.
2. **New AI Technologies & Releases** — new models, APIs, open-source releases, and notable new AI features.
3. **DevOps & AI Infrastructure** — AIOps, CI/CD automation, observability, security, inference/serving, Kubernetes/cloud tooling.
4. **AI Engineering & AI-DLC** — agent frameworks, MCP, evals, spec-driven/agentic development, code review, testing, governance, and AI Development Life Cycle practices.
5. **AI Software Factories & Agentic Workflows** — autonomous coding pipelines, multi-agent software production, dark/automated software factories, and real-world case studies.
6. **Notable AI People & Perspectives** — key launches, essays, talks, threads, or announcements from founders, researchers, and engineers.
7. **Worth Trying / Actionable Takeaway** — 1-3 concrete tools, repos, or practices to explore today.

Formatting & quality rules:
- Run multiple targeted web searches across all topics above before writing.
- Cite concrete dates and inline Markdown links to primary sources whenever available.
- If a section genuinely has little breaking news in the last 24-48 hours, include the most significant recent development from the past week and label its date clearly rather than fabricating news.
- Never invent URLs, quotes, or product names.
- Keep it crisp, scannable, and practical (no fluff).
{dedup_block}"""


def extract_sources(response: types.GenerateContentResponse) -> list[tuple[str, str]]:
    """Extract unique (title, url) pairs from Gemini grounding metadata."""
    sources: list[tuple[str, str]] = []
    seen_urls: set[str] = set()

    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        metadata = getattr(candidate, "grounding_metadata", None)
        if not metadata:
            continue
        chunks = getattr(metadata, "grounding_chunks", None) or []
        for chunk in chunks:
            web = getattr(chunk, "web", None)
            if not web:
                continue
            url = (getattr(web, "uri", None) or "").strip()
            title = (getattr(web, "title", None) or url).strip()
            if url and url not in seen_urls:
                seen_urls.add(url)
                sources.append((title, url))

    return sources


def generate_briefing(today_str: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is required.")

    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    previous_context = load_recent_digests(today_str)
    prompt = build_prompt(today_str, previous_context)

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        tools=[types.Tool(google_search=types.GoogleSearch())],
        temperature=0.2,
    )

    print(f"Generating briefing for {today_str} using model '{model}' with Google Search grounding...")
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=config,
    )

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise RuntimeError("Gemini returned an empty response.")

    sources = extract_sources(response)
    header = f"# Daily AI Briefing — {today_str}\n\n"
    full_md = text if text.lstrip().startswith("# ") else header + text

    if sources:
        source_lines = "\n".join(f"- [{title}]({url})" for title, url in sources)
        full_md = f"{full_md}\n\n---\n\n## Grounded Sources\n\n{source_lines}\n"
    else:
        full_md = f"{full_md}\n"

    return full_md


def render_email_html(md_text: str, today_str: str) -> str:
    body_html = markdown.markdown(
        md_text,
        extensions=["extra", "sane_lists", "nl2br"],
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Daily AI Briefing — {today_str}</title>
</head>
<body style="margin:0;padding:0;background-color:#f4f5f7;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#1f2937;line-height:1.6;">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background-color:#f4f5f7;padding:24px 12px;">
    <tr>
      <td align="center">
        <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:720px;background-color:#ffffff;border-radius:10px;border:1px solid #e5e7eb;overflow:hidden;">
          <tr>
            <td style="background-color:#111827;color:#ffffff;padding:20px 28px;">
              <div style="font-size:12px;letter-spacing:0.08em;text-transform:uppercase;color:#9ca3af;">Daily Intelligence Digest</div>
              <div style="font-size:22px;font-weight:700;margin-top:4px;">AI, DevOps, AI-DLC &amp; Software Factories</div>
              <div style="font-size:13px;color:#d1d5db;margin-top:4px;">{today_str} &middot; Generated with live AI web search</div>
            </td>
          </tr>
          <tr>
            <td style="padding:24px 28px;font-size:15px;">
              {body_html}
            </td>
          </tr>
          <tr>
            <td style="background-color:#f9fafb;border-top:1px solid #e5e7eb;padding:14px 28px;font-size:12px;color:#6b7280;">
              Sent automatically by your GitHub Actions Daily AI Briefing workflow.
            </td>
          </tr>
        </table>
      </td>
    </tr>
  </table>
</body>
</html>
"""


def send_email(subject: str, md_text: str, html_text: str) -> None:
    gmail_address = os.environ.get("GMAIL_ADDRESS", "").strip()
    gmail_password = os.environ.get("GMAIL_APP_PASSWORD", "").strip()
    recipient = os.environ.get("RECIPIENT_EMAIL", "").strip() or gmail_address

    if not gmail_address or not gmail_password:
        raise RuntimeError(
            "GMAIL_ADDRESS and GMAIL_APP_PASSWORD are required to send email. "
            "Set DRY_RUN=true to skip email delivery."
        )

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = f"Daily AI Briefing <{gmail_address}>"
    msg["To"] = recipient

    msg.attach(MIMEText(md_text, "plain", "utf-8"))
    msg.attach(MIMEText(html_text, "html", "utf-8"))

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
        server.login(gmail_address, gmail_password)
        server.sendmail(gmail_address, [recipient], msg.as_string())

    print(f"Email sent successfully to {recipient}.")


def main() -> int:
    now_ist = dt.datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    dry_run = os.environ.get("DRY_RUN", "false").strip().lower() in {"1", "true", "yes"}

    briefing_md = generate_briefing(today_str)

    DIGESTS_DIR.mkdir(parents=True, exist_ok=True)
    digest_path = DIGESTS_DIR / f"{today_str}.md"
    digest_path.write_text(briefing_md, encoding="utf-8")
    print(f"Saved digest to {digest_path}.")

    if dry_run:
        print("DRY_RUN is enabled; skipping email send.")
        return 0

    subject = f"Daily AI Briefing — {today_str} (DevOps, AI-DLC & Software Factories)"
    html_text = render_email_html(briefing_md, today_str)
    send_email(subject, briefing_md, html_text)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
