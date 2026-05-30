# MLBetsGo — Complete Setup Guide

## What runs automatically

| When | What |
|------|------|
| Every day at 10 AM ET | Fetches yesterday's results, updates features, runs inference, sends Telegram notification, commits picks to repo |
| Every Sunday | Full model retrain on updated season data |
| On demand (phone) | Trigger any run manually via GitHub Actions |

---

## Step 1 — Add GitHub Secrets

Go to your repo on GitHub → **Settings → Secrets and variables → Actions → New repository secret**.

| Secret name | How to get it |
|---|---|
| `ODDS_API_KEY` | Sign up at [the-odds-api.com](https://the-odds-api.com) (free tier: 500 requests/month, more than enough) |
| `TELEGRAM_BOT_TOKEN` | See Step 2 |
| `TELEGRAM_CHAT_ID` | See Step 2 |

---

## Step 2 — Create your Telegram bot (5 minutes)

This is how picks reach your phone automatically.

1. Open Telegram and message **@BotFather**
2. Send `/newbot` and follow the prompts → you get a token like `123456:ABC-xyz`
3. Add that as `TELEGRAM_BOT_TOKEN` in GitHub Secrets
4. **Start a chat with your new bot** (search for the bot name you chose, tap Start)
5. Open this URL in your browser (replace `TOKEN`):
   ```
   https://api.telegram.org/botTOKEN/getUpdates
   ```
6. Find `"chat"` → `"id"` in the JSON — that number is your `TELEGRAM_CHAT_ID`
7. Add it as `TELEGRAM_CHAT_ID` in GitHub Secrets

> **Group chats**: You can add the bot to a Telegram group and use the group's chat ID so multiple people receive picks.

---

## Step 3 — One-time historical backfill

This seeds the database with 6 seasons of training data. Run it once from GitHub.

1. Go to your repo → **Actions** tab
2. Select **"Historical Data Backfill"** in the left sidebar
3. Click **"Run workflow"**
4. Set start year: `2019`, end year: `2024`
5. Click the green **"Run workflow"** button
6. Wait ~30–90 minutes (it's downloading from Baseball Reference)

After it finishes, the model is trained and the daily pipeline is fully operational.

---

## Step 4 — Triggering from your phone

### Option A: GitHub mobile app (no setup required)
1. Install **GitHub** from the App Store / Google Play
2. Navigate to your repo → **Actions**
3. Tap **"MLB Daily Pipeline"**
4. Tap **"Run workflow"** (top right)
5. Optionally set a date or force-retrain, then tap **Run**

### Option B: View picks on your phone
- Every day after 10 AM ET, open your repo on GitHub mobile
- Navigate to **`picks/latest.md`** — it shows today's recommendations
- Or browse `picks/YYYY-MM-DD.md` for any historical date

### Option C: Telegram (automatic — no action needed after Step 2)
- Picks arrive as a Telegram message automatically every day at ~10 AM ET

---

## Pipeline overview

```
GitHub Actions (daily @ 10 AM ET)
│
├── 01_init_db.py     — ensure schema exists
├── 02_etl_pipeline.py — fetch yesterday's game results + today's odds
│                        (pybaseball schedule_and_record + FanGraphs + The-Odds-API)
├── 03_features.py    — compute EWMA rolling features (alpha=0.25, shift(1) anti-leak)
├── 04_train.py       — retrain XGBoost on Sundays or if model missing
├── 05_inference.py   — score today's games → P(home win) → Kelly sizing
│                        writes picks/YYYY-MM-DD.md + picks/latest.md
└── notify.py         — send Telegram message with picks summary
```

---

## Environment variables (optional overrides)

| Variable | Default | Effect |
|---|---|---|
| `ODDS_API_KEY` | — | Required for market odds |
| `TELEGRAM_BOT_TOKEN` | — | Required for phone notifications |
| `TELEGRAM_CHAT_ID` | — | Required for phone notifications |
| `EWMA_ALPHA` | `0.25` | EWMA decay (higher = more weight on recent games) |
| `KELLY_FRACTION` | `0.25` | Fraction of full Kelly to bet (0.25 = 25%) |
| `MAX_KELLY_BET` | `0.05` | Max bet as fraction of bankroll (5%) |
| `MIN_EDGE` | `0.03` | Minimum edge (3%) to flag a bet |

Set these in GitHub Secrets or a local `.env` file (copy `.env.example`).

---

## Running locally

```bash
# Install deps
pip install -r requirements.txt

# Copy and fill in your API keys
cp .env.example .env

# Initialize DB
python scripts/01_init_db.py

# Backfill 2019-2024 (slow — grab a coffee)
python scripts/06_backfill.py --start 2019 --end 2024

# Compute features
python scripts/03_features.py

# Train model
python scripts/04_train.py

# Run today's picks
python scripts/05_inference.py

# Send Telegram (if .env has the token/chat_id)
python scripts/notify.py
```

---

## The math

**EWMA** (α = 0.25, half-life ≈ 2.4 games): weights recent games exponentially more than old ones.

**Kelly Criterion** (fractional, 25%):
```
f* = (p × (b+1) − 1) / b   × 0.25
```
where `p` = model probability, `b` = decimal odds − 1. Capped at 5% of bankroll.

**De-vigged implied probability**: market overround is removed before computing edge, so the comparison is fair.
