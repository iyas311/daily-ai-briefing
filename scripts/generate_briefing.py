"""Generate a daily AI briefing using Gemini live web search (Tavily tool or Google Search grounding) and email it."""

from __future__ import annotations

import datetime as dt
import html
import json
import os
import re
import smtplib
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

from google import genai
from google.genai import types

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")
DIGESTS_DIR = Path("digests")
MAX_PREVIOUS_DIGESTS = 3
MAX_PREVIOUS_CHARS = 6000
MAX_TAVILY_CALLS = 8
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Visual styling per section keyword (accent border, badge bg, badge text, label prefix)
SECTION_STYLES: list[tuple[tuple[str, ...], dict[str, str]]] = [
    (("top headlines", "tl;dr"), {"accent": "#4f46e5", "bg": "#eef2ff", "badge_bg": "#e0e7ff", "badge_fg": "#3730a3", "icon": "&#9889;", "tag": "TL;DR"}),
    (("new ai technologies", "releases"), {"accent": "#0284c7", "bg": "#ffffff", "badge_bg": "#e0f2fe", "badge_fg": "#075985", "icon": "&#128640;", "tag": "RELEASES"}),
    (("devops", "infrastructure"), {"accent": "#0d9488", "bg": "#ffffff", "badge_bg": "#ccfbf1", "badge_fg": "#115e59", "icon": "&#9881;&#65039;", "tag": "DEVOPS"}),
    (("ai engineering", "ai-dlc"), {"accent": "#7c3aed", "bg": "#ffffff", "badge_bg": "#ede9fe", "badge_fg": "#5b21b6", "icon": "&#129504;", "tag": "AI-DLC"}),
    (("software factories", "agentic workflows"), {"accent": "#ea580c", "bg": "#ffffff", "badge_bg": "#ffedd5", "badge_fg": "#9a3412", "icon": "&#127981;", "tag": "FACTORIES"}),
    (("notable ai people", "perspectives"), {"accent": "#db2777", "bg": "#ffffff", "badge_bg": "#fce7f3", "badge_fg": "#9d174d", "icon": "&#128100;", "tag": "PEOPLE"}),
    (("worth trying", "actionable"), {"accent": "#16a34a", "bg": "#f0fdf4", "badge_bg": "#dcfce7", "badge_fg": "#166534", "icon": "&#9989;", "tag": "TRY TODAY"}),
    (("sources",), {"accent": "#64748b", "bg": "#f8fafc", "badge_bg": "#e2e8f0", "badge_fg": "#334155", "icon": "&#128279;", "tag": "SOURCES"}),
]
DEFAULT_SECTION_STYLE = {"accent": "#334155", "bg": "#ffffff", "badge_bg": "#f1f5f9", "badge_fg": "#334155", "icon": "&#8226;", "tag": "UPDATE"}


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


def build_prompt(today_str: str, previous_context: str, using_tavily: bool) -> str:
    dedup_block = ""
    if previous_context:
        dedup_block = f"""
### Already Covered Recently (Do NOT repeat unless there is a major new update)
{previous_context}
"""

    search_instruction = (
        f"Use the `search_web` tool (up to {MAX_TAVILY_CALLS} targeted searches — aim for 5-7 focused queries covering all sections, using `time_range='day'` or `'week'` and `topic='news'` or `'general'`) to research the **latest news, launches, features, articles, tools, and notable people from the past 24-48 hours** (prioritize verified, fresh items with direct links)."
        if using_tavily
        else "Use live **Google Search** to research the **latest news, launches, features, articles, tools, and notable people from the past 24-48 hours** (prioritize verified, fresh items with direct links)."
    )

    return f"""You are an expert AI & DevOps technology analyst preparing a concise, high-signal daily briefing for **{today_str} (IST)**.

{search_instruction}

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
- Never invent URLs, quotes, or product names — only use URLs returned by search.
- Keep it crisp, scannable, and practical (no fluff).
{dedup_block}"""


def extract_grounding_sources(response: types.GenerateContentResponse) -> list[tuple[str, str]]:
    """Extract unique (title, url) pairs from Gemini Google Search grounding metadata."""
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


def make_tavily_tool(tavily_api_key: str, sources_out: dict[str, str]):
    """Build a Gemini-callable live web search tool backed by Tavily's REST API."""
    state = {"calls": 0}

    def search_web(query: str, time_range: str = "week", topic: str = "general") -> str:
        """Search the live web using Tavily and return titles, URLs, publish dates, and snippets.

        Args:
            query: Focused web search query.
            time_range: Recency filter — one of "day", "week", or "month".
            topic: Search category — "news" for breaking news or "general" for broader tech coverage.
        """
        if state["calls"] >= MAX_TAVILY_CALLS:
            return (
                f"Search limit reached ({MAX_TAVILY_CALLS} calls). "
                "Stop searching and write the complete briefing now using the results already gathered."
            )

        state["calls"] += 1
        safe_time_range = time_range if time_range in {"day", "week", "month"} else "week"
        safe_topic = topic if topic in {"general", "news"} else "general"

        payload = {
            "query": query,
            "search_depth": "basic",
            "topic": safe_topic,
            "time_range": safe_time_range,
            "max_results": 6,
            "exclude_domains": ["instagram.com", "tiktok.com", "pinterest.com"],
        }
        req = urllib.request.Request(
            TAVILY_SEARCH_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {tavily_api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        print(f"  [Tavily {state['calls']}/{MAX_TAVILY_CALLS}] query={query!r} time_range={safe_time_range} topic={safe_topic}")
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            return f"Tavily search failed (HTTP {exc.code}): {err_body}"
        except Exception as exc:
            return f"Tavily search failed: {exc}"

        results = data.get("results") or []
        if not results:
            return f"No results found for query: {query}"

        lines: list[str] = []
        for idx, item in enumerate(results, start=1):
            title = (item.get("title") or "Untitled").strip()
            url = (item.get("url") or "").strip()
            published = (item.get("published_date") or "").strip()
            snippet = (item.get("content") or "").strip().replace("\n", " ")[:450]
            if url and url not in sources_out:
                sources_out[url] = title
            date_part = f" (published: {published})" if published else ""
            lines.append(f"{idx}. {title}{date_part}\n   URL: {url}\n   Snippet: {snippet}")

        return "\n".join(lines)

    return search_web


def generate_briefing(today_str: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is required.")

    tavily_api_key = os.environ.get("TAVILY_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    previous_context = load_recent_digests(today_str)
    client = genai.Client(api_key=api_key)

    if tavily_api_key:
        print(f"Generating briefing for {today_str} using model '{model}' with Tavily agentic web search...")
        collected_sources: dict[str, str] = {}
        search_tool = make_tavily_tool(tavily_api_key, collected_sources)
        prompt = build_prompt(today_str, previous_context, using_tavily=True)
        config = types.GenerateContentConfig(
            tools=[search_tool],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                maximum_remote_calls=MAX_TAVILY_CALLS,
            ),
            temperature=0.2,
        )
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        sources = [(title, url) for url, title in collected_sources.items()]
    else:
        print(f"Generating briefing for {today_str} using model '{model}' with Google Search grounding...")
        prompt = build_prompt(today_str, previous_context, using_tavily=False)
        config = types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.2,
        )
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        sources = extract_grounding_sources(response)

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise RuntimeError("Gemini returned an empty response.")

    header = f"# Daily AI Briefing — {today_str}\n\n"
    full_md = text if text.lstrip().startswith("# ") else header + text

    if sources:
        source_lines = "\n".join(f"- [{title}]({url})" for title, url in sources)
        full_md = f"{full_md}\n\n---\n\n## Sources\n\n{source_lines}\n"
    else:
        full_md = f"{full_md}\n"

    return full_md


def _get_section_style(title: str) -> dict[str, str]:
    lower = title.lower()
    for keywords, style in SECTION_STYLES:
        if any(k in lower for k in keywords):
            return style
    return DEFAULT_SECTION_STYLE


def _domain_from_url(url: str) -> str:
    try:
        host = urllib.parse.urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def _inline_md_to_html(text: str, link_color: str = "#2563eb") -> str:
    """Convert inline Markdown (links, bold, italic, code) to email-safe HTML."""
    tokens: list[str] = []

    def stash(html_snippet: str) -> str:
        idx = len(tokens)
        tokens.append(html_snippet)
        return f"\x00{idx}\x00"

    # Links: [label](url)
    def replace_link(match: re.Match[str]) -> str:
        label = html.escape(match.group(1))
        url = html.escape(match.group(2).strip(), quote=True)
        return stash(
            f'<a href="{url}" target="_blank" style="color:{link_color};'
            f'text-decoration:none;border-bottom:1px solid #bfdbfe;font-weight:500;'
            f'word-break:break-word;overflow-wrap:anywhere;">{label}</a>'
        )

    # Inline code: `code`
    def replace_code(match: re.Match[str]) -> str:
        code = html.escape(match.group(1))
        return stash(
            f'<code style="font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;'
            f'font-size:13px;background-color:#f1f5f9;color:#0f172a;padding:1px 5px;'
            f'border-radius:4px;word-break:break-word;">{code}</code>'
        )

    raw = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", replace_link, text)
    raw = re.sub(r"`([^`]+)`", replace_code, raw)
    raw = html.escape(raw)
    # Bold **text**
    raw = re.sub(
        r"\*\*(.+?)\*\*",
        r'<strong style="color:#0f172a;font-weight:700;">\1</strong>',
        raw,
    )
    # Italic *text*
    raw = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", raw)

    for idx, snippet in enumerate(tokens):
        raw = raw.replace(f"\x00{idx}\x00", snippet)
    return raw


def _parse_briefing_sections(md_text: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Parse briefing Markdown into [(section_title, [(kind, content), ...]), ...].

    kind is one of: 'bullet', 'numbered', 'para'.
    Skips the top-level '# Daily AI Briefing' H1 and horizontal rules.
    """
    sections: list[tuple[str, list[tuple[str, str]]]] = []
    current_title = ""
    current_items: list[tuple[str, str]] = []

    def flush() -> None:
        if current_title or current_items:
            sections.append((current_title, current_items[:]))

    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if not line or re.fullmatch(r"-{3,}|\*{3,}", line):
            continue
        if line.startswith("# ") and not line.startswith("## "):
            # Skip duplicate H1 (shown in hero banner)
            continue
        heading_match = re.match(r"^#{2,4}\s+(.+)$", line)
        if heading_match:
            flush()
            current_title = heading_match.group(1).strip()
            current_items = []
            continue

        bullet_match = re.match(r"^[-*•]\s+(.+)$", line)
        if bullet_match:
            current_items.append(("bullet", bullet_match.group(1).strip()))
            continue

        num_match = re.match(r"^(\d+)[.)]\s+(.+)$", line)
        if num_match:
            current_items.append(("numbered", num_match.group(2).strip()))
            continue

        current_items.append(("para", line))

    flush()
    return sections


def _extract_preheader(sections: list[tuple[str, list[tuple[str, str]]]]) -> str:
    """Pull a concise first headline for Gmail's inbox preview text."""
    for title, items in sections:
        if "headline" in title.lower() or "tl;dr" in title.lower():
            for _, text in items:
                plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
                plain = re.sub(r"[*_`]", "", plain).strip()
                if plain:
                    return plain[:140]
    return "Your daily digest covering AI releases, DevOps, AI-DLC, software factories, and notable people."


def _render_section_card(title: str, items: list[tuple[str, str]]) -> str:
    style = _get_section_style(title)
    is_sources = "sources" in title.lower()
    accent = style["accent"]
    card_bg = style["bg"]
    badge_bg = style["badge_bg"]
    badge_fg = style["badge_fg"]
    icon = style["icon"]
    tag = style["tag"]
    safe_title = html.escape(title)

    rows_html: list[str] = []
    num_counter = 0

    for idx, (kind, content) in enumerate(items):
        is_last = idx == len(items) - 1
        border_bottom = "none" if is_last else "1px solid #e2e8f0"

        if is_sources:
            link_match = re.match(r"^\[([^\]]+)\]\((https?://[^)\s]+)\)$", content.strip())
            if link_match:
                src_title = html.escape(link_match.group(1).strip())
                src_url = html.escape(link_match.group(2).strip(), quote=True)
                domain = html.escape(_domain_from_url(link_match.group(2).strip()))
                rows_html.append(
                    f'<tr><td style="padding:10px 0;border-bottom:{border_bottom};">'
                    f'<a href="{src_url}" target="_blank" style="display:block;text-decoration:none;'
                    f'color:#0f172a;font-size:14px;font-weight:500;line-height:1.4;'
                    f'word-break:break-word;overflow-wrap:anywhere;">{src_title}</a>'
                    f'<div style="font-size:12px;color:#64748b;margin-top:2px;">{domain} &#8599;</div>'
                    f"</td></tr>"
                )
            else:
                rows_html.append(
                    f'<tr><td style="padding:8px 0;border-bottom:{border_bottom};'
                    f'font-size:13px;color:#475569;line-height:1.45;word-break:break-word;">'
                    f"{_inline_md_to_html(content)}</td></tr>"
                )
        elif kind == "numbered":
            num_counter += 1
            rows_html.append(
                f'<tr><td style="padding:11px 0;border-bottom:{border_bottom};">'
                f'<table role="presentation" width="100%" cellspacing="0" cellpadding="0"><tr>'
                f'<td valign="top" width="32" style="padding-top:2px;">'
                f'<div style="width:22px;height:22px;line-height:22px;text-align:center;'
                f'border-radius:999px;background-color:{accent};color:#ffffff;'
                f'font-size:12px;font-weight:700;">{num_counter}</div></td>'
                f'<td valign="top" style="font-size:15px;line-height:1.58;color:#1e293b;'
                f'word-break:break-word;overflow-wrap:anywhere;">'
                f"{_inline_md_to_html(content)}</td>"
                f"</tr></table></td></tr>"
            )
        elif kind == "bullet":
            rows_html.append(
                f'<tr><td style="padding:11px 0;border-bottom:{border_bottom};">'
                f'<table role="presentation" width="100%" cellspacing="0" cellpadding="0"><tr>'
                f'<td valign="top" width="16" style="padding-top:7px;">'
                f'<div style="width:6px;height:6px;border-radius:999px;background-color:{accent};"></div></td>'
                f'<td valign="top" style="font-size:15px;line-height:1.58;color:#1e293b;'
                f'word-break:break-word;overflow-wrap:anywhere;">'
                f"{_inline_md_to_html(content)}</td>"
                f"</tr></table></td></tr>"
            )
        else:
            rows_html.append(
                f'<tr><td style="padding:9px 0;border-bottom:{border_bottom};'
                f'font-size:15px;line-height:1.58;color:#1e293b;'
                f'word-break:break-word;overflow-wrap:anywhere;">'
                f"{_inline_md_to_html(content)}</td></tr>"
            )

    header_block = ""
    if safe_title:
        header_block = (
            f'<div style="margin-bottom:8px;">'
            f'<span style="display:inline-block;background-color:{badge_bg};color:{badge_fg};'
            f'font-size:11px;font-weight:700;letter-spacing:0.06em;padding:3px 9px;'
            f'border-radius:999px;text-transform:uppercase;">{icon}&nbsp; {tag}</span>'
            f"</div>"
            f'<h2 style="margin:0 0 8px 0;font-size:18px;font-weight:700;line-height:1.3;'
            f'color:#0f172a;">{safe_title}</h2>'
        )

    return (
        f'<table role="presentation" width="100%" cellspacing="0" cellpadding="0" '
        f'class="card" style="margin:0 0 14px 0;background-color:{card_bg};'
        f'border:1px solid #e2e8f0;border-left:4px solid {accent};border-radius:12px;'
        f'overflow:hidden;">'
        f'<tr><td class="card-pad" style="padding:18px 18px 12px 18px;">'
        f"{header_block}"
        f'<table role="presentation" width="100%" cellspacing="0" cellpadding="0">'
        f'{"".join(rows_html)}'
        f"</table>"
        f"</td></tr></table>"
    )


def render_email_html(md_text: str, today_str: str) -> str:
    sections = _parse_briefing_sections(md_text)
    preheader = html.escape(_extract_preheader(sections))
    cards_html = "\n".join(_render_section_card(title, items) for title, items in sections)
    repo_url = "https://github.com/iyas311/daily-ai-briefing/blob/main/digests/" + today_str + ".md"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="color-scheme" content="light" />
  <meta name="supported-color-schemes" content="light" />
  <title>Daily AI Briefing &mdash; {today_str}</title>
  <style>
    body, table, td, a {{ -webkit-text-size-adjust: 100%; -ms-text-size-adjust: 100%; }}
    table, td {{ mso-table-lspace: 0pt; mso-table-rspace: 0pt; border-collapse: collapse; }}
    @media only screen and (max-width: 600px) {{
      .outer-pad {{ padding: 10px 8px !important; }}
      .hero-pad {{ padding: 20px 16px !important; border-radius: 12px !important; }}
      .hero-title {{ font-size: 21px !important; }}
      .card {{ border-radius: 10px !important; margin-bottom: 12px !important; }}
      .card-pad {{ padding: 15px 14px 8px 14px !important; }}
      .footer-pad {{ padding: 14px 12px !important; }}
    }}
  </style>
</head>
<body style="margin:0;padding:0;background-color:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#1e293b;">
  <!-- Hidden inbox preview text -->
  <div style="display:none;max-height:0;overflow:hidden;opacity:0;color:transparent;mso-hide:all;">
    {preheader}&nbsp;&zwnj;&nbsp;&zwnj;&nbsp;&zwnj;&nbsp;&zwnj;&nbsp;&zwnj;
  </div>

  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background-color:#f1f5f9;">
    <tr>
      <td align="center" class="outer-pad" style="padding:20px 12px;">
        <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:640px;width:100%;">
          <!-- Hero Header -->
          <tr>
            <td style="padding-bottom:14px;">
              <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background:linear-gradient(135deg,#0f172a 0%,#1e293b 100%);background-color:#0f172a;border-radius:14px;overflow:hidden;">
                <tr>
                  <td class="hero-pad" style="padding:24px 22px;color:#ffffff;">
                    <div style="margin-bottom:10px;">
                      <span style="display:inline-block;background-color:#334155;color:#e2e8f0;font-size:11px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;padding:4px 10px;border-radius:999px;">&#128240; Daily AI Briefing &middot; {today_str}</span>
                    </div>
                    <h1 class="hero-title" style="margin:0;font-size:24px;font-weight:800;line-height:1.25;color:#ffffff;letter-spacing:-0.01em;">AI, DevOps, AI-DLC &amp; Software Factories</h1>
                    <p style="margin:8px 0 0 0;font-size:14px;line-height:1.45;color:#cbd5e1;">Curated with live AI web search &middot; Optimized for quick mobile reading</p>
                  </td>
                </tr>
              </table>
            </td>
          </tr>

          <!-- Section Cards -->
          <tr>
            <td>
              {cards_html}
            </td>
          </tr>

          <!-- Footer -->
          <tr>
            <td class="footer-pad" align="center" style="padding:14px 16px 24px 16px;font-size:12px;line-height:1.5;color:#64748b;">
              <a href="{repo_url}" target="_blank" style="display:inline-block;background-color:#0f172a;color:#ffffff;text-decoration:none;font-size:13px;font-weight:600;padding:9px 16px;border-radius:8px;margin-bottom:10px;">Read on GitHub &#8599;</a><br />
              Sent automatically every day at 7:00 PM IST by your GitHub Actions workflow.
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
    resend_latest = os.environ.get("RESEND_LATEST", "false").strip().lower() in {"1", "true", "yes"}

    if resend_latest:
        existing = sorted(DIGESTS_DIR.glob("*.md"), reverse=True)
        if not existing:
            raise RuntimeError("No saved digest found in digests/ to resend.")
        digest_path = existing[0]
        today_str = digest_path.stem
        briefing_md = digest_path.read_text(encoding="utf-8")
        print(f"Re-sending saved digest {digest_path} with updated mobile HTML layout...")
    else:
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
