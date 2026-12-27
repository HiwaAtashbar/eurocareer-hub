import html
import json
import os
import smtplib
import ssl
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import requests

JOBS_FILE = Path("daily_jobs.json")
STATE_FILE = Path("notified_ids.json")
RETENTION_DAYS = 30


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_state(state: dict):
    cutoff = (datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)).date().isoformat()
    pruned = {k: v for k, v in state.items() if v >= cutoff}
    with STATE_FILE.open("w", encoding="utf-8") as f:
        json.dump(pruned, f, ensure_ascii=False, indent=2)


def prepare_briefing(payload: dict, seen_ids: dict) -> dict:
    jobs = payload.get("jobs", [])
    new_jobs = [j for j in jobs if j.get("id") not in seen_ids]

    clean_90_new = [
        j for j in new_jobs
        if j.get("fitScore", 0) >= 90 and not j.get("knockoutFlags")
    ]
    other_new = [
        j for j in new_jobs
        if j not in clean_90_new and j.get("fitScore", 0) >= 75
    ][:5]

    return {
        "updated_at": payload.get("updatedAt", datetime.now(timezone.utc).isoformat()),
        "total_scanned": payload.get("totalScanned", len(jobs)),
        "clean_90_new": clean_90_new[:10],
        "other_new": other_new,
        "fallback_top": jobs[:3] if not (clean_90_new or other_new) else [],
    }


def build_telegram_html(briefing: dict, dashboard_url: str) -> str:
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    clean_90 = briefing["clean_90_new"]
    other_new = briefing["other_new"]

    lines = [
        f"<b>EuroCareer Hub | Morning Briefing ({today_str})</b>",
        f"Scanned: <b>{briefing['total_scanned']}</b> | New 90%+ Clean Matches: <b>{len(clean_90)}</b>",
        "",
    ]

    if clean_90:
        lines.append("<b>Priority 90%+ Matches (New Today):</b>")
        for idx, j in enumerate(clean_90, 1):
            title = html.escape(j.get("title", "Untitled"))
            org = html.escape(j.get("organization", "Unknown"))
            city = html.escape(j.get("city", ""))
            country = html.escape(j.get("country", ""))
            track = html.escape(j.get("bestTrack", j.get("domain", "")))
            score = j.get("fitScore", 0)
            e5 = j.get("semanticScore", "-")
            ce = j.get("rerankScore", "-")
            url = html.escape(j.get("applyUrl", ""), quote=True)

            loc = f"{city}, {country}".strip(", ")
            link_part = f'<a href="{url}">Apply Link</a>' if url else "No direct link"
            lines.append(
                f"{idx}. <b>[{score}%] {title}</b>\n"
                f"   {org} ({loc})\n"
                f"   Track: {track} | E5: {e5} | CE: {ce}\n"
                f"   {link_part}"
            )
        lines.append("")

    if other_new:
        lines.append("<b>Other Notable New Matches (75%+):</b>")
        for j in other_new:
            title = html.escape(j.get("title", "Untitled"))
            org = html.escape(j.get("organization", "Unknown"))
            score = j.get("fitScore", 0)
            flags = j.get("knockoutFlags") or []
            flag_note = f" | Flags: {html.escape(', '.join(flags))}" if flags else ""
            url = html.escape(j.get("applyUrl", ""), quote=True)
            link_part = f' - <a href="{url}">Open</a>' if url else ""
            lines.append(f"- <b>[{score}%]</b> {title} @ {org}{flag_note}{link_part}")
        lines.append("")

    if not clean_90 and not other_new:
        lines.append("No brand-new high-fit roles found since yesterday's scan.")
        if briefing["fallback_top"]:
            lines.append("\n<b>Top Active Roles Still Open:</b>")
            for j in briefing["fallback_top"]:
                title = html.escape(j.get("title", "Untitled"))
                org = html.escape(j.get("organization", "Unknown"))
                score = j.get("fitScore", 0)
                lines.append(f"- <b>[{score}%]</b> {title} @ {org}")
        lines.append("")

    if dashboard_url:
        safe_dash = html.escape(dashboard_url, quote=True)
        lines.append(f'<a href="{safe_dash}">Open EuroCareer Hub Dashboard</a>')

    message = "\n".join(lines)
    # Telegram hard limit is 4096 characters
    if len(message) > 3950:
        message = message[:3900] + "\n...\n(Truncated - open dashboard for full list)"
    return message


def send_telegram(briefing: dict, dashboard_url: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[Telegram] Skipped (TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set).")
        return False

    text = build_telegram_html(briefing, dashboard_url)
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    resp = requests.post(url, json=payload, timeout=20)
    resp.raise_for_status()
    print("[Telegram] Morning briefing sent successfully.")
    return True


def build_email_html(briefing: dict, dashboard_url: str) -> str:
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    clean_90 = briefing["clean_90_new"]
    other_new = briefing["other_new"]

    def render_rows(items: list[dict]) -> str:
        rows = []
        for j in items:
            score = j.get("fitScore", 0)
            badge_bg = "#166534" if score >= 90 else "#1d4ed8"
            title = html.escape(j.get("title", "Untitled"))
            org = html.escape(j.get("organization", "Unknown"))
            loc = html.escape(f"{j.get('city', '')}, {j.get('country', '')}".strip(", "))
            track = html.escape(j.get("bestTrack", j.get("domain", "")))
            lang = html.escape(j.get("languages", ""))
            e5 = j.get("semanticScore", "-")
            ce = j.get("rerankScore", "-")
            flags = j.get("knockoutFlags") or []
            flag_html = (
                f"<div style='color:#b91c1c;font-size:12px;margin-top:4px;'>Warning: {html.escape(', '.join(flags))}</div>"
                if flags
                else "<div style='color:#15803d;font-size:12px;margin-top:4px;'>Clean Gatekeeper</div>"
            )
            url = html.escape(j.get("applyUrl", ""), quote=True)
            btn = (
                f"<a href='{url}' style='display:inline-block;padding:6px 12px;background:#0f172a;color:#ffffff;"
                f"text-decoration:none;border-radius:6px;font-size:12px;'>Apply</a>"
                if url
                else ""
            )
            rows.append(
                f"<tr>"
                f"<td style='padding:12px;border-bottom:1px solid #e2e8f0;vertical-align:top;width:72px;'>"
                f"<span style='display:inline-block;padding:5px 9px;background:{badge_bg};color:#fff;"
                f"border-radius:6px;font-weight:bold;font-size:13px;'>{score}%</span></td>"
                f"<td style='padding:12px;border-bottom:1px solid #e2e8f0;vertical-align:top;'>"
                f"<div style='font-weight:600;font-size:15px;color:#0f172a;'>{title}</div>"
                f"<div style='font-size:13px;color:#475569;margin-top:2px;'>{org} &middot; {loc} &middot; {lang}</div>"
                f"<div style='font-size:12px;color:#64748b;margin-top:4px;'>Track: {track} | E5: {e5} | CE: {ce}</div>"
                f"{flag_html}</td>"
                f"<td style='padding:12px;border-bottom:1px solid #e2e8f0;vertical-align:top;text-align:right;width:85px;'>"
                f"{btn}</td>"
                f"</tr>"
            )
        return "".join(rows)

    sections = ""
    if clean_90:
        sections += (
            "<h3 style='color:#0f172a;margin:20px 0 8px;'>Priority 90%+ Clean Matches (New Today)</h3>"
            f"<table style='width:100%;border-collapse:collapse;background:#ffffff;border:1px solid #e2e8f0;'>"
            f"{render_rows(clean_90)}</table>"
        )
    if other_new:
        sections += (
            "<h3 style='color:#0f172a;margin:24px 0 8px;'>Other Notable New Matches (75%+)</h3>"
            f"<table style='width:100%;border-collapse:collapse;background:#ffffff;border:1px solid #e2e8f0;'>"
            f"{render_rows(other_new)}</table>"
        )
    if not clean_90 and not other_new:
        sections += (
            "<p style='color:#475569;background:#f8fafc;padding:14px;border-radius:8px;border:1px solid #e2e8f0;'>"
            "No brand-new high-fit positions appeared since yesterday's 08:00 scan.</p>"
        )

    dash_cta = (
        f"<p style='margin-top:24px;'><a href='{html.escape(dashboard_url, quote=True)}' "
        f"style='display:inline-block;padding:10px 18px;background:#2563eb;color:#ffffff;"
        f"text-decoration:none;border-radius:8px;font-weight:600;'>Open EuroCareer Hub Dashboard</a></p>"
        if dashboard_url
        else ""
    )

    return f"""
    <html>
      <body style="font-family:Arial,Helvetica,sans-serif;background:#f1f5f9;padding:24px;color:#0f172a;">
        <div style="max-width:720px;margin:0 auto;background:#ffffff;padding:24px;border-radius:12px;border:1px solid #e2e8f0;">
          <h2 style="margin:0 0 6px;color:#0f172a;">EuroCareer Hub &mdash; 08:00 Morning Briefing</h2>
          <p style="margin:0 0 16px;color:#64748b;font-size:13px;">
            Date: {today_str} | Total Scanned: {briefing['total_scanned']} | New 90%+ Clean Matches: {len(clean_90)}
          </p>
          {sections}
          {dash_cta}
        </div>
      </body>
    </html>
    """


def send_email(briefing: dict, dashboard_url: str) -> bool:
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    email_to = os.getenv("EMAIL_TO", "").strip()
    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "465"))

    if not smtp_user or not smtp_pass or not email_to:
        print("[Email] Skipped (SMTP_USER, SMTP_PASS, or EMAIL_TO not set).")
        return False

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    n90 = len(briefing["clean_90_new"])
    subject = f"EuroCareer Hub ({today_str}): {n90} New 90%+ Matches"

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = email_to
    msg.attach(MIMEText(build_email_html(briefing, dashboard_url), "html", "utf-8"))

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL(smtp_host, smtp_port, context=context, timeout=25) as server:
        server.login(smtp_user, smtp_pass)
        server.sendmail(smtp_user, [email_to], msg.as_string())

    print("[Email] Morning briefing sent successfully.")
    return True


def main():
    payload = load_json(JOBS_FILE, None)
    if not payload:
        print("[Error] daily_jobs.json not found or invalid.")
        return

    seen_ids = load_json(STATE_FILE, {})
    briefing = prepare_briefing(payload, seen_ids)
    dashboard_url = os.getenv("DASHBOARD_URL", "").strip()

    sent_any = False
    try:
        sent_any = send_telegram(briefing, dashboard_url) or sent_any
    except Exception as exc:
        print(f"[Warn] Telegram notification failed: {exc}")

    try:
        sent_any = send_email(briefing, dashboard_url) or sent_any
    except Exception as exc:
        print(f"[Warn] Email notification failed: {exc}")

    if sent_any:
        today_iso = datetime.now(timezone.utc).date().isoformat()
        for j in briefing["clean_90_new"] + briefing["other_new"]:
            if j.get("id"):
                seen_ids[j["id"]] = today_iso
        save_state(seen_ids)
        print(f"[State] Updated notified_ids.json ({len(seen_ids)} tracked IDs).")
    else:
        print("[Info] No notification channel was configured or succeeded; state unchanged.")


if __name__ == "__main__":
    main()
