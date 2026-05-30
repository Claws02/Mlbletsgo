"""
Initialize the MLBetsGo SQLite database.
Run once: python scripts/01_init_db.py
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "mlbetsgo.db")


def get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db() -> None:
    conn = get_connection()
    cur = conn.cursor()

    cur.executescript("""
    -- Master team lookup; maps all abbreviation variants to a canonical key
    CREATE TABLE IF NOT EXISTS teams (
        team_id     TEXT PRIMARY KEY,   -- canonical abbrev, e.g. 'NYY'
        full_name   TEXT NOT NULL,
        league      TEXT NOT NULL       -- 'AL' or 'NL'
    );

    -- One row per completed game
    CREATE TABLE IF NOT EXISTS games (
        game_id        TEXT PRIMARY KEY,  -- '{date}_{away}_{home}'
        game_date      TEXT NOT NULL,     -- YYYY-MM-DD
        season         INTEGER NOT NULL,
        home_team      TEXT NOT NULL REFERENCES teams(team_id),
        away_team      TEXT NOT NULL REFERENCES teams(team_id),
        home_score     INTEGER,
        away_score     INTEGER,
        home_win       INTEGER,           -- 1 = home won, 0 = away won, NULL = not played
        home_starter   TEXT,
        away_starter   TEXT,
        venue          TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_games_date   ON games(game_date);
    CREATE INDEX IF NOT EXISTS idx_games_season ON games(season);
    CREATE INDEX IF NOT EXISTS idx_games_home   ON games(home_team);
    CREATE INDEX IF NOT EXISTS idx_games_away   ON games(away_team);

    -- Per-game team-level pitching & batting aggregates (raw, no rolling)
    CREATE TABLE IF NOT EXISTS team_game_stats (
        stat_id        INTEGER PRIMARY KEY AUTOINCREMENT,
        game_id        TEXT NOT NULL REFERENCES games(game_id),
        team_id        TEXT NOT NULL REFERENCES teams(team_id),
        is_home        INTEGER NOT NULL,  -- 1 = home, 0 = away
        -- Batting
        runs_scored    REAL,
        hits           REAL,
        obp            REAL,
        slg            REAL,
        woba           REAL,
        k_pct          REAL,  -- strikeout %
        bb_pct         REAL,  -- walk %
        -- Pitching (starter)
        starter_era    REAL,
        starter_fip    REAL,
        starter_whip   REAL,
        starter_k9     REAL,
        starter_bb9    REAL,
        starter_ip     REAL,
        -- Bullpen
        bullpen_era    REAL,
        -- Defense
        fielding_pct   REAL
    );

    CREATE INDEX IF NOT EXISTS idx_tgs_game ON team_game_stats(game_id);
    CREATE INDEX IF NOT EXISTS idx_tgs_team ON team_game_stats(team_id);

    -- Pre-computed EWMA rolling features (one row per team per game_date)
    CREATE TABLE IF NOT EXISTS rolling_features (
        feature_id          INTEGER PRIMARY KEY AUTOINCREMENT,
        team_id             TEXT NOT NULL REFERENCES teams(team_id),
        as_of_date          TEXT NOT NULL,  -- date BEFORE the game (no look-ahead)
        -- Batting EWMA
        ewma_runs           REAL,
        ewma_obp            REAL,
        ewma_slg            REAL,
        ewma_woba           REAL,
        ewma_k_pct          REAL,
        ewma_bb_pct         REAL,
        -- Pitching EWMA
        ewma_starter_era    REAL,
        ewma_starter_fip    REAL,
        ewma_starter_whip   REAL,
        ewma_starter_k9     REAL,
        ewma_bullpen_era    REAL,
        -- Context
        rest_days           INTEGER,
        home_win_pct_30d    REAL,
        away_win_pct_30d    REAL,
        UNIQUE(team_id, as_of_date)
    );

    CREATE INDEX IF NOT EXISTS idx_rf_team_date ON rolling_features(team_id, as_of_date);

    -- Market odds (moneyline) per game
    CREATE TABLE IF NOT EXISTS market_odds (
        odds_id        INTEGER PRIMARY KEY AUTOINCREMENT,
        game_id        TEXT NOT NULL REFERENCES games(game_id),
        bookmaker      TEXT NOT NULL,
        home_ml        INTEGER,   -- American moneyline, e.g. -130
        away_ml        INTEGER,
        fetched_at     TEXT NOT NULL,  -- ISO timestamp
        UNIQUE(game_id, bookmaker)
    );

    -- Model predictions
    CREATE TABLE IF NOT EXISTS predictions (
        pred_id         INTEGER PRIMARY KEY AUTOINCREMENT,
        game_id         TEXT NOT NULL REFERENCES games(game_id),
        model_version   TEXT NOT NULL,
        home_win_prob   REAL NOT NULL,   -- model P(home wins)
        implied_home    REAL,            -- market implied P(home wins)
        edge            REAL,            -- home_win_prob - implied_home
        kelly_fraction  REAL,
        recommended_bet TEXT,            -- 'HOME', 'AWAY', or 'PASS'
        created_at      TEXT NOT NULL,
        UNIQUE(game_id, model_version)
    );
    """)

    # Seed canonical team list (30 MLB teams)
    teams = [
        ("ARI", "Arizona Diamondbacks",     "NL"),
        ("ATL", "Atlanta Braves",           "NL"),
        ("BAL", "Baltimore Orioles",        "AL"),
        ("BOS", "Boston Red Sox",           "AL"),
        ("CHC", "Chicago Cubs",             "NL"),
        ("CWS", "Chicago White Sox",        "AL"),
        ("CIN", "Cincinnati Reds",          "NL"),
        ("CLE", "Cleveland Guardians",      "AL"),
        ("COL", "Colorado Rockies",         "NL"),
        ("DET", "Detroit Tigers",           "AL"),
        ("HOU", "Houston Astros",           "AL"),
        ("KC",  "Kansas City Royals",       "AL"),
        ("LAA", "Los Angeles Angels",       "AL"),
        ("LAD", "Los Angeles Dodgers",      "NL"),
        ("MIA", "Miami Marlins",            "NL"),
        ("MIL", "Milwaukee Brewers",        "NL"),
        ("MIN", "Minnesota Twins",          "AL"),
        ("NYM", "New York Mets",            "NL"),
        ("NYY", "New York Yankees",         "AL"),
        ("OAK", "Oakland Athletics",        "AL"),
        ("PHI", "Philadelphia Phillies",    "NL"),
        ("PIT", "Pittsburgh Pirates",       "NL"),
        ("SD",  "San Diego Padres",         "NL"),
        ("SEA", "Seattle Mariners",         "AL"),
        ("SF",  "San Francisco Giants",     "NL"),
        ("STL", "St. Louis Cardinals",      "NL"),
        ("TB",  "Tampa Bay Rays",           "AL"),
        ("TEX", "Texas Rangers",            "AL"),
        ("TOR", "Toronto Blue Jays",        "AL"),
        ("WSH", "Washington Nationals",     "NL"),
    ]
    cur.executemany(
        "INSERT OR IGNORE INTO teams (team_id, full_name, league) VALUES (?,?,?)",
        teams,
    )

    conn.commit()
    conn.close()
    print(f"Database initialized at: {os.path.abspath(DB_PATH)}")


if __name__ == "__main__":
    init_db()
