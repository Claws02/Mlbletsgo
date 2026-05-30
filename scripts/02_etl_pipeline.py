"""
Daily ETL pipeline.
- Fetches completed game results for yesterday via pybaseball
- Fetches today's schedule
- Pulls moneyline odds from The-Odds-API (free tier)
- Inserts/updates SQLite tables

Usage:
    python scripts/02_etl_pipeline.py [--date YYYY-MM-DD]

Environment variables:
    ODDS_API_KEY  - free key from the-odds-api.com
"""

import argparse
import json
import logging
import os
import sqlite3
from datetime import date, timedelta

import pandas as pd
import requests
from pybaseball import schedule_and_record

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "mlbetsgo.db")

ODDS_API_KEY = os.getenv("ODDS_API_KEY", "")
ODDS_API_URL = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds/"

# Canonical abbreviation map: pybaseball team name -> our team_id
# pybaseball uses full city names in schedule_and_record; statcast uses standard abbrevs.
TEAM_NAME_MAP: dict[str, str] = {
    "Arizona Diamondbacks":    "ARI",
    "Atlanta Braves":          "ATL",
    "Baltimore Orioles":       "BAL",
    "Boston Red Sox":          "BOS",
    "Chicago Cubs":            "CHC",
    "Chicago White Sox":       "CWS",
    "Cincinnati Reds":         "CIN",
    "Cleveland Guardians":     "CLE",
    "Cleveland Indians":       "CLE",  # historical
    "Colorado Rockies":        "COL",
    "Detroit Tigers":          "DET",
    "Houston Astros":          "HOU",
    "Kansas City Royals":      "KC",
    "Los Angeles Angels":      "LAA",
    "Los Angeles Dodgers":     "LAD",
    "Miami Marlins":           "MIA",
    "Milwaukee Brewers":       "MIL",
    "Minnesota Twins":         "MIN",
    "New York Mets":           "NYM",
    "New York Yankees":        "NYY",
    "Oakland Athletics":       "OAK",
    "Philadelphia Phillies":   "PHI",
    "Pittsburgh Pirates":      "PIT",
    "San Diego Padres":        "SD",
    "Seattle Mariners":        "SEA",
    "San Francisco Giants":    "SF",
    "St. Louis Cardinals":     "STL",
    "Tampa Bay Rays":          "TB",
    "Texas Rangers":           "TEX",
    "Toronto Blue Jays":       "TOR",
    "Washington Nationals":    "WSH",
    # Statcast / FanGraphs abbreviations (already canonical)
    "ARI": "ARI", "ATL": "ATL", "BAL": "BAL", "BOS": "BOS",
    "CHC": "CHC", "CWS": "CWS", "CIN": "CIN", "CLE": "CLE",
    "COL": "COL", "DET": "DET", "HOU": "HOU", "KC":  "KC",
    "LAA": "LAA", "LAD": "LAD", "MIA": "MIA", "MIL": "MIL",
    "MIN": "MIN", "NYM": "NYM", "NYY": "NYY", "OAK": "OAK",
    "PHI": "PHI", "PIT": "PIT", "SD":  "SD",  "SEA": "SEA",
    "SF":  "SF",  "STL": "STL", "TB":  "TB",  "TEX": "TEX",
    "TOR": "TOR", "WSH": "WSH",
}

MLB_TEAMS = list(set(TEAM_NAME_MAP.values()))


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def canonical(name: str) -> str | None:
    return TEAM_NAME_MAP.get(name)


def make_game_id(game_date: str, away: str, home: str) -> str:
    return f"{game_date}_{away}_{home}"


# ---------------------------------------------------------------------------
# Results ingestion
# ---------------------------------------------------------------------------

def fetch_season_schedule(year: int, team: str) -> pd.DataFrame:
    """Pull schedule_and_record for a team/year, return with standardized cols."""
    try:
        df = schedule_and_record(year, team)
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        # Normalize date column
        if "Date" in df.columns:
            df["game_date"] = pd.to_datetime(df["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
        return df
    except Exception as exc:
        log.warning("schedule_and_record failed for %s %d: %s", team, year, exc)
        return pd.DataFrame()


def ingest_completed_games(target_date: date, conn: sqlite3.Connection) -> int:
    """Ingest all completed games for target_date across all teams."""
    year = target_date.year
    date_str = target_date.strftime("%Y-%m-%d")
    inserted = 0
    seen: set[str] = set()

    for team_abbr in MLB_TEAMS:
        df = fetch_season_schedule(year, team_abbr)
        if df.empty:
            continue

        day_games = df[df.get("game_date", pd.Series(dtype=str)) == date_str]
        if day_games.empty:
            continue

        for _, row in day_games.iterrows():
            # Determine home/away from 'Home_Away' column (pybaseball uses '@' prefix for away)
            is_away = str(row.get("Home_Away", "")).strip().startswith("@")
            opp_raw = str(row.get("Opp", "")).strip()
            opp = canonical(opp_raw)
            team_id = canonical(team_abbr)

            if not opp or not team_id:
                continue

            if is_away:
                home_team, away_team = opp, team_id
            else:
                home_team, away_team = team_id, opp

            game_id = make_game_id(date_str, away_team, home_team)
            if game_id in seen:
                continue
            seen.add(game_id)

            # Scores
            try:
                rslt = str(row.get("R", "")).strip()
                ra   = str(row.get("RA", "")).strip()
                runs  = int(rslt) if rslt.isdigit() else None
                runs_a = int(ra) if ra.isdigit() else None
            except (ValueError, TypeError):
                runs = runs_a = None

            if is_away:
                home_score, away_score = runs_a, runs
            else:
                home_score, away_score = runs, runs_a

            home_win = None
            if home_score is not None and away_score is not None:
                home_win = 1 if home_score > away_score else 0

            conn.execute(
                """INSERT OR REPLACE INTO games
                   (game_id, game_date, season, home_team, away_team,
                    home_score, away_score, home_win)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (game_id, date_str, year, home_team, away_team,
                 home_score, away_score, home_win),
            )
            inserted += 1

    conn.commit()
    log.info("Ingested %d games for %s", inserted, date_str)
    return inserted


# ---------------------------------------------------------------------------
# Odds ingestion
# ---------------------------------------------------------------------------

def american_to_implied(ml: int) -> float:
    """Convert American moneyline to implied probability."""
    if ml > 0:
        return 100 / (ml + 100)
    else:
        return abs(ml) / (abs(ml) + 100)


def fetch_odds(conn: sqlite3.Connection) -> None:
    """Pull today's MLB moneylines from The-Odds-API and store them."""
    if not ODDS_API_KEY:
        log.warning("ODDS_API_KEY not set — skipping odds fetch")
        return

    params = {
        "apiKey": ODDS_API_KEY,
        "regions": "us",
        "markets": "h2h",
        "oddsFormat": "american",
        "dateFormat": "iso",
    }
    try:
        resp = requests.get(ODDS_API_URL, params=params, timeout=15)
        resp.raise_for_status()
        events = resp.json()
    except Exception as exc:
        log.error("Odds API fetch failed: %s", exc)
        return

    from datetime import datetime, timezone
    fetched_at = datetime.now(timezone.utc).isoformat()

    for event in events:
        game_date = event.get("commence_time", "")[:10]  # YYYY-MM-DD
        home_raw = event.get("home_team", "")
        away_raw = event.get("away_team", "")
        home_team = canonical(home_raw)
        away_team = canonical(away_raw)
        if not home_team or not away_team:
            continue

        game_id = make_game_id(game_date, away_team, home_team)

        for bookmaker in event.get("bookmakers", []):
            bk_key = bookmaker.get("key", "")
            for market in bookmaker.get("markets", []):
                if market.get("key") != "h2h":
                    continue
                home_ml = away_ml = None
                for outcome in market.get("outcomes", []):
                    team_canon = canonical(outcome.get("name", ""))
                    price = outcome.get("price")
                    if team_canon == home_team:
                        home_ml = price
                    elif team_canon == away_team:
                        away_ml = price

                if home_ml is not None and away_ml is not None:
                    conn.execute(
                        """INSERT OR REPLACE INTO market_odds
                           (game_id, bookmaker, home_ml, away_ml, fetched_at)
                           VALUES (?,?,?,?,?)""",
                        (game_id, bk_key, home_ml, away_ml, fetched_at),
                    )

    conn.commit()
    log.info("Odds ingestion complete")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", help="Target date YYYY-MM-DD (default: yesterday)")
    args = parser.parse_args()

    if args.date:
        target_date = date.fromisoformat(args.date)
    else:
        target_date = date.today() - timedelta(days=1)

    conn = get_connection()
    ingest_completed_games(target_date, conn)
    fetch_odds(conn)
    conn.close()


if __name__ == "__main__":
    main()
