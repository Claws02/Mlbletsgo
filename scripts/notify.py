"""
Telegram notification — sends today's picks to your phone.

Setup (one-time):
  1. Message @BotFather on Telegram → /newbot → copy the API token
  2. Start a chat with your new bot (send it any message)
  3. Open: https://api.telegram.org/bot{TOKEN}/getUpdates
     Find "chat" → "id" in the JSON — that is your CHAT_ID
  4. Add both as GitHub Secrets:
       TELEGRAM_BOT_TOKEN  = 123456:ABC-...
       TELEGRAM_CHAT_ID    = -1001234567890  (or your personal chat id)

Usage:
    python scripts/notify.py [--date YYYY-MM-DD]
"""

import argparse
import logging
import os
import sqlite3
from datetime import date
from typing import Optional

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DB_PATH         = os.path.join(os.path.dirname(__file__), "..", "data", "mlbetsgo.db")
BOT_TOKEN       = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID         = os.getenv("TELEGRAM_CHAT_ID", "")
TELEGRAM_API    = "https://api.telegram.org/bot{token}/sendMessage"


def get_connection() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH)


def load_predictions(conn: sqlite3.Connection, game_date: str) -> list[dict]:
    query = """
    SELECT
        p.game_id,
        g.home_team,
        g.away_team,
        p.home_win_prob,
        p.implied_home,
        p.edge,
        p.kelly_fraction,
        p.recommended_bet
    FROM predictions p
    JOIN games g ON p.game_id = g.game_id
    WHERE g.game_date = ?
    ORDER BY ABS(COALESCE(p.edge, 0)) DESC
    """
    import pandas as pd
    df = pd.read_sql_query(query, conn, params=(game_date,))
    return df.to_dict("records")


def format_message(preds: list[dict], game_date: str) -> str:
    bets  = [p for p in preds if p["recommended_bet"] != "PASS"]
    passs = [p for p in preds if p["recommended_bet"] == "PASS"]

    lines = [
        f"⚾ *MLB Picks — {game_date}*",
        "",
    ]

    if bets:
        lines.append(f"✅ *+EV BETS FOUND ({len(bets)})*")
        lines.append("━━━━━━━━━━━━━━━━━━━━")
        for b in bets:
            side  = b["recommended_bet"]
            team  = b["home_team"] if side == "HOME" else b["away_team"]
            model = f"{b['home_win_prob']*100:.1f}%" if side == "HOME" else f"{(1-b['home_win_prob'])*100:.1f}%"
            imp   = f"{b['implied_home']*100:.1f}%" if b["implied_home"] else "N/A"
            edge  = f"{b['edge']*100:+.1f}%" if b["edge"] is not None else "N/A"
            kelly = f"{b['kelly_fraction']*100:.1f}%" if b["kelly_fraction"] else "N/A"
            lines += [
                f"",
                f"🏠 *{b['away_team']} @ {b['home_team']}*",
                f"   BET: *{side} ({team})*",
                f"   Model: {model} | Market: {imp} | Edge: {edge}",
                f"   Kelly: {kelly} of bankroll",
            ]
    else:
        lines.append("📋 No +EV bets found today")

    if passs:
        lines += [
            "",
            f"⏭ PASS ({len(passs)} games below edge threshold):",
        ]
        for p in passs:
            prob = f"{p['home_win_prob']*100:.0f}%"
            lines.append(f"   • {p['away_team']} @ {p['home_team']} ({prob} home)")

    lines += [
        "",
        "─────────────────────",
        "_25% fractional Kelly | max 5% per game_",
    ]
    return "\n".join(lines)


def send_telegram(message: str) -> bool:
    if not BOT_TOKEN or not CHAT_ID:
        log.warning("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set — skipping notification")
        return False

    url = TELEGRAM_API.format(token=BOT_TOKEN)
    payload = {
        "chat_id":    CHAT_ID,
        "text":       message,
        "parse_mode": "Markdown",
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        resp.raise_for_status()
        log.info("Telegram notification sent (chat_id=%s)", CHAT_ID)
        return True
    except Exception as exc:
        log.error("Telegram send failed: %s", exc)
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None)
    args = parser.parse_args()

    game_date = args.date or date.today().isoformat()

    conn  = get_connection()
    preds = load_predictions(conn, game_date)
    conn.close()

    if not preds:
        log.warning("No predictions in DB for %s — has 05_inference.py run?", game_date)
        msg = f"⚾ MLB Picks — {game_date}\n\nNo predictions available (inference may not have run)."
    else:
        msg = format_message(preds, game_date)

    print(msg)
    send_telegram(msg)


if __name__ == "__main__":
    main()
