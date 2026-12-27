# EuroCareer Hub - Automated 08:00 CET Transformer Job Pipeline

Automated job and research opportunity aggregator, 3-stage multilingual transformer ranker, and 08:00 CET morning briefing pipeline for Germany and Europe.

## Included Files

- `fetch_daily_jobs.py`: 3-stage pipeline (Arbeitnow + Bundesagentur fuer Arbeit + EURAXESS + German Market Gatekeeper + `intfloat/multilingual-e5-small` 4-Track Max-Pooling + `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`).
- `notify_morning_briefing.py`: Sends deduplicated 08:00 morning briefings via Telegram and/or SMTP Email using `notified_ids.json`.
- `requirements.txt`: Python dependencies.
- `.github/workflows/daily_0800_cet.yml`: GitHub Actions daily scheduler for 08:00 `Europe/Berlin` (handles CET/CEST automatically).
- `daily_jobs.json` & `notified_ids.json`: Initial state files.

## Quick Setup on GitHub

1. Download `eurocareer-hub.html` from the chat preview, rename it to `index.html`, and place it in the root of this repository alongside these files.
2. Push all files to a GitHub repository (make sure the hidden `.github/workflows/daily_0800_cet.yml` folder is included).
3. Enable **GitHub Pages**: `Settings -> Pages -> Source: Deploy from a branch -> main / (root)`.
4. Add your notification secrets under `Settings -> Secrets and variables -> Actions`:
   - Telegram: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`
   - Email (Gmail App Password): `SMTP_USER`, `SMTP_PASS`, `EMAIL_TO` (optional: `SMTP_HOST`, `SMTP_PORT`)
   - Dashboard link (optional): `DASHBOARD_URL` (e.g., `https://<username>.github.io/eurocareer-hub/`)
5. Go to **Actions -> Daily 08:00 Germany Transformer Job Sync -> Run workflow** for your first live run.

## Local Test on Windows (Anaconda / PowerShell)

```powershell
conda create -n eurocareer python=3.11 -y
conda activate eurocareer
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
python fetch_daily_jobs.py
```
