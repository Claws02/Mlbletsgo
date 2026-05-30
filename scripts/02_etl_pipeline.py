"""
Daily ETL pipeline — v2

Populates three tables each run:
  games            — one row per completed game (R, RA, home_win)
  team_game_stats  — one row per team per game (R + season-level FanGraphs stats)
  market_odds      — today's moneylines from The-Odds-API

Usage:
    python scripts/02_etl_pipeline.py [--date YYYY-MM-DD] [--skip-odds]

Environment variables:
    ODDS_API_KEY  — free key from the-odds-api.com
"""

import argparse
import logging
import os
import sqlite3
from datetime import date, timedelta
from typing import Optional

import pandas as pd
import requests
from pybaseball import schedule_and_record, team_batting, team_pitching

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "mlbetsgo.db")

ODDS_API_KEY = os.getenv("ODDS_API_KEY", "")
ODDS_API_URL = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds/"

# Canonical team ID map — covers Baseball Reference names, Statcast abbrevs,
# AND FanGraphs abbreviations (which differ in 6 cases).
TEAM_NAME_MAP: dict[str, str] = {
    # Full names (Baseball Reference / pybaseball schedule_and_record)
    "Arizona Diamondbacks":  "ARI", "Atlanta Braves":        "ATL",
    "Baltimore Orioles":     "BAL", "Boston Red Sox":        "BOS",
    "Chicago Cubs":          "CHC", "Chicago White Sox":     "CWS",
    "Cincinnati Reds":       "CIN", "Cleveland Guardians":   "CLE",
    "Cleveland Indians":     "CLE", "Colorado Rockies":      "COL",
    "Detroit Tigers":        "DET", "Houston Astros":        "HOU",
    "Kansas City Royals":    "KC",  "Los Angeles Angels":    "LAA",
    "Los Angeles Dodgers":   "LAD", "Miami Marlins":         "MIA",
    "Milwaukee Brewers":     "MIL", "Minnesota Twins":       "MIN",
    "New York Mets":         "NYM", "New York Yankees":      "NYY",
    "Oakland Athletics":     "OAK", "Philadelphia Phillies": "PHI",
    "Pittsburgh Pirates":    "PIT", "San Diego Padres":      "SD",
    "Seattle Mariners":      "SEA", "San Francisco Giants":  "SF",
    "St. Louis Cardinals":   "STL", "Tampa Bay Rays":        "TB",
    "Texas Rangers":         "TEX", "Toronto Blue Jays":     "TOR",
    "Washington Nationals":  "WSH",
    # Standard abbreviations (pass-through)
    "ARI": "ARI", "ATL": "ATL", "BAL": "BAL", "BOS": "BOS",
    "CHC": "CHC", "CWS": "CWS", "CIN": "CIN", "CLE": "CLE",
    "COL": "COL", "DET": "DET", "HOU": "HOU", "KC":  "KC",
    "LAA": "LAA", "LAD": "LAD", "MIA": "MIA", "MIL": "MIL",
    "MIN": "MIN", "NYM": "NYM", "NYY": "NYY", "OAK": "OAK",
    "PHI": "PHI", "PIT": "PIT", "SD":  "SD",  "SEA": "SEA",
    "SF":  "SF",  "STL": "STL", "TB":  "TB",  "TEX": "TEX",
    "TOR": "TOR", "WSH": "WSH",
    # FanGraphs abbreviations that differ from canonical
    "CHW": "CWS", "KCR": "KC", "SDP": "SD",
    "SFG": "SF",  "TBR": "TB", "WSN": "WSH",
}

MLB_TEAMS = sorted(set(TEAM_NAME_MAP.values()))


def get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def canonical(name: str) -> Optional[str]:
    return TEAM_NAME_MAP.get(str(name).strip())


def make_game_id(game_date: str, away: str, home: str) -> str:
    return f"{game_date}_{away}_{home}"


def _float(val) -> Optional[float]:
    try:
        v = float(val)
        import math
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _pct(val) -> Optional[float]:
    """Normalise percentages: FanGraphs sometimes returns 22.5 instead of 0.225."""
    f = _float(val)
    if f is None:
        return None
    return f / 100.0 if f > 1.0 else f


# ---------------------------------------------------------------------------
# FanGraphs season stats (batting & pitching)
# ---------------------------------------------------------------------------

def fetch_fg_batting(year: int) -> dict[str, dict]:
    """Return {canonical_team_id: {obp, slg, woba, k_pct, bb_pct}} for the season."""
    try:
        df = team_batting(year, year)
        if df is None or df.empty:
            return {}
    except Exception as exc:
        log.warning("team_batting(%d) failed: %s", year, exc)
        return {}

    result: dict[str, dict] = {}
    for _, row in df.iterrows():
        team = canonical(str(row.get("Team", "")))
        if not team:
            continue
        result[team] = {
            "obp":    _float(row.get("OBP")),
            "slg":    _float(row.get("SLG")),
            "woba":   _float(row.get("wOBA")),
            "k_pct":  _pct(row.get("K%")),
            "bb_pct": _pct(row.get("BB%")),
        }
    log.info("FanGraphs batting loaded for %d teams (season %d)", len(result), year)
    return result


def fetch_fg_pitching(year: int) -> dict[str, dict]:
    """Return {canonical_team_id: {era, fip, whip, k9, bb9}} for the season."""
    try:
        df = team_pitching(year, year)
        if df is None or df.empty:
            return {}
    except Exception as exc:
        log.warning("team_pitching(%d) failed: %s", year, exc)
        return {}

    result: dict[str, dict] = {}
    for _, row in df.iterrows():
        team = canonical(str(row.get("Team", "")))
        if not team:
            continue
        result[team] = {
            "era":   _float(row.get("ERA")),
            "fip":   _float(row.get("FIP")),
            "whip":  _float(row.get("WHIP")),
            "k9":    _float(row.get("K/9")),
            "bb9":   _float(row.get("BB/9")),
        }
    log.info("FanGraphs pitching loaded for %d teams (season %d)", len(result), year)
    return result


# ---------------------------------------------------------------------------
# Game ingestion
# ---------------------------------------------------------------------------

def ingest_season_for_team(
    team_abbr: str,
    year: int,
    conn: sqlite3.Connection,
    date_filter: Optional[str],
    batting_stats: dict,
    pitching_stats: dict,
) -> int:
    """Fetch one team's schedule, insert into games + team_game_stats."""
    try:
        df = schedule_and_record(year, team_abbr)
    except Exception as exc:
        log.warning("schedule_and_record(%d, %s) failed: %s", year, team_abbr, exc)
        return 0

    if df is None or df.empty:
        return 0

    # Normalise date
    if "Date" in df.columns:
        df["game_date"] = pd.to_datetime(df["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    else:
        return 0

    if date_filter:
        df = df[df["game_date"] == date_filter]

    team_id = canonical(team_abbr)
    if not team_id:
        return 0

    bat = batting_stats.get(team_id, {})
    pit = pitching_stats.get(team_id, {})

    inserted = 0
    for _, row in df.iterrows():
        game_date = row.get("game_date")
        if not game_date or game_date == "NaT":
            continue

        is_away = str(row.get("Home_Away", "")).strip().startswith("@")
        opp_raw = str(row.get("Opp", "")).strip()
        opp = canonical(opp_raw)
        if not opp:
            continue

        home_team = opp    if is_away else team_id
        away_team = team_id if is_away else opp

        game_id = make_game_id(game_date, away_team, home_team)

        # Parse scores
        r_str  = str(row.get("R",  "")).strip()
        ra_str = str(row.get("RA", "")).strip()
        try:
            runs    = int(r_str)  if r_str.isdigit()  else None
            runs_vs = int(ra_str) if ra_str.isdigit() else None
        except (ValueError, TypeError):
            runs = runs_vs = None

        if is_away:
            home_score, away_score = runs_vs, runs
        else:
            home_score, away_score = runs, runs_vs

        home_win: Optional[int] = None
        if home_score is not None and away_score is not None:
            home_win = 1 if home_score > away_score else 0

        # Only insert completed games with a result
        if home_win is None:
            continue

        conn.execute(
            """INSERT OR REPLACE INTO games
               (game_id, game_date, season, home_team, away_team,
                home_score, away_score, home_win)
               VALUES (?,?,?,?,?,?,?,?)""",
            (game_id, game_date, year, home_team, away_team,
             home_score, away_score, home_win),
        )

        is_home_int = 0 if is_away else 1
        # runs_scored from THIS team's perspective
        team_runs = runs

        conn.execute(
            """INSERT OR REPLACE INTO team_game_stats
               (game_id, team_id, is_home,
                runs_scored,
                obp, slg, woba, k_pct, bb_pct,
                starter_era, starter_fip, starter_whip,
                starter_k9, starter_bb9,
                bullpen_era)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                game_id, team_id, is_home_int,
                team_runs,
                bat.get("obp"),  bat.get("slg"),  bat.get("woba"),
                bat.get("k_pct"), bat.get("bb_pct"),
                pit.get("era"),  pit.get("fip"),  pit.get("whip"),
                pit.get("k9"),   pit.get("bb9"),
                pit.get("era"),  # bullpen_era — team ERA as proxy
            ),
        )
        inserted += 1

    return inserted


def ingest_year(
    year: int,
    conn: sqlite3.Connection,
    date_filter: Optional[str] = None,
) -> int:
    """Ingest all teams for a given year (optionally filtered to one date)."""
    log.info("Fetching FanGraphs season stats for %d…", year)
    batting  = fetch_fg_batting(year)
    pitching = fetch_fg_pitching(year)

    total = 0
    for team in MLB_TEAMS:
        n = ingest_season_for_team(team, year, conn, date_filter, batting, pitching)
        total += n

    conn.commit()
    label = date_filter or str(year)
    log.info("Ingested %d team-game rows for %s", total, label)
    return total


# ---------------------------------------------------------------------------
# Odds ingestion
# ---------------------------------------------------------------------------

def fetch_odds(conn: sqlite3.Connection) -> None:
    """Pull today's MLB moneylines from The-Odds-API."""
    if not ODDS_API_KEY:
        log.warning("ODDS_API_KEY not set — skipping odds fetch")
        return

    params = {
        "apiKey":      ODDS_API_KEY,
        "regions":     "us",
        "markets":     "h2h",
        "oddsFormat":  "american",
        "dateFormat":  "iso",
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
        game_date  = event.get("commence_time", "")[:10]
        home_raw   = event.get("home_team", "")
        away_raw   = event.get("away_team", "")
        home_team  = canonical(home_raw)
        away_team  = canonical(away_raw)
        if not home_team or not away_team:
            continue

        game_id = make_game_id(game_date, away_team, home_team)

        # Ensure game row exists (may be a future game not yet in games table)
        conn.execute(
            """INSERT OR IGNORE INTO games
               (game_id, game_date, season, home_team, away_team)
               VALUES (?,?,?,?,?)""",
            (game_id, game_date, int(game_date[:4]), home_team, away_team),
        )

        for bookmaker in event.get("bookmakers", []):
            bk_key = bookmaker.get("key", "")
            for market in bookmaker.get("markets", []):
                if market.get("key") != "h2h":
                    continue
                home_ml = away_ml = None
                for outcome in market.get("outcomes", []):
                    tc = canonical(outcome.get("name", ""))
                    price = outcome.get("price")
                    if tc == home_team:
                        home_ml = price
                    elif tc == away_team:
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
    parser.add_argument("--date",       help="Target date YYYY-MM-DD (default: yesterday)")
    parser.add_argument("--year",       type=int, help="Ingest full season year instead of one date")
    parser.add_argument("--skip-odds",  action="store_true")
    args = parser.parse_args()

    conn = get_connection()

    if args.year:
        ingest_year(args.year, conn)
    else:
        target = date.fromisoformat(args.date) if args.date else date.today() - timedelta(days=1)
        ingest_year(target.year, conn, date_filter=target.strftime("%Y-%m-%d"))

    if not args.skip_odds:
        fetch_odds(conn)

    conn.close()


if __name__ == "__main__":
    main()
