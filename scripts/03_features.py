"""
Feature engineering: compute per-team EWMA rolling features.

For each team, walks through their game history in chronological order and
applies exponentially-weighted moving averages so that recent games receive
higher weight. All features are computed from data PRIOR to each game to
prevent look-ahead bias.

Usage:
    python scripts/03_features.py [--season YYYY] [--alpha 0.25]

Parameters:
    --season  Only recompute features for this season (default: all)
    --alpha   EWMA decay parameter in (0,1); higher = more weight on recent games
              Default 0.25 (half-life ≈ 2.4 games)
"""

import argparse
import logging
import os
import sqlite3
from datetime import date, timedelta

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "mlbetsgo.db")

DEFAULT_ALPHA = 0.25  # EWMA span-equivalent ≈ 7 games


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def load_team_stats(conn: sqlite3.Connection, season_filter: int | None) -> pd.DataFrame:
    """Load raw per-game team stats joined with game metadata."""
    season_clause = f"AND g.season = {season_filter}" if season_filter else ""
    query = f"""
    SELECT
        tgs.team_id,
        g.game_date,
        g.season,
        g.game_id,
        g.home_team,
        g.away_team,
        tgs.is_home,
        tgs.runs_scored,
        tgs.obp,
        tgs.slg,
        tgs.woba,
        tgs.k_pct,
        tgs.bb_pct,
        tgs.starter_era,
        tgs.starter_fip,
        tgs.starter_whip,
        tgs.starter_k9,
        tgs.bullpen_era,
        CASE WHEN tgs.is_home = 1 AND g.home_win = 1 THEN 1
             WHEN tgs.is_home = 0 AND g.home_win = 0 THEN 1
             ELSE 0 END AS won
    FROM team_game_stats tgs
    JOIN games g ON tgs.game_id = g.game_id
    WHERE g.home_win IS NOT NULL
    {season_clause}
    ORDER BY tgs.team_id, g.game_date
    """
    return pd.read_sql_query(query, conn)


EWMA_COLS = [
    "runs_scored", "obp", "slg", "woba", "k_pct", "bb_pct",
    "starter_era", "starter_fip", "starter_whip", "starter_k9",
    "bullpen_era",
]

EWMA_FEATURE_MAP = {
    "runs_scored":   "ewma_runs",
    "obp":           "ewma_obp",
    "slg":           "ewma_slg",
    "woba":          "ewma_woba",
    "k_pct":         "ewma_k_pct",
    "bb_pct":        "ewma_bb_pct",
    "starter_era":   "ewma_starter_era",
    "starter_fip":   "ewma_starter_fip",
    "starter_whip":  "ewma_starter_whip",
    "starter_k9":    "ewma_starter_k9",
    "bullpen_era":   "ewma_bullpen_era",
}


def compute_rolling_win_pct(games: pd.DataFrame, window: int = 30) -> tuple[pd.Series, pd.Series]:
    """
    Return rolling home/away win% over last `window` calendar days.
    Computed as of each game's date (exclusive — uses prior games only).
    """
    home_wpct = pd.Series(index=games.index, dtype=float)
    away_wpct = pd.Series(index=games.index, dtype=float)

    dates = pd.to_datetime(games["game_date"])
    home_win = games["won"] & (games["is_home"] == 1)
    away_win = games["won"] & (games["is_home"] == 0)

    for i, (idx, row) in enumerate(games.iterrows()):
        cutoff = dates.iloc[i] - timedelta(days=window)
        mask = (dates.iloc[:i] >= cutoff) & (dates.iloc[:i] < dates.iloc[i])
        if mask.sum() == 0:
            home_wpct.iloc[i] = np.nan
            away_wpct.iloc[i] = np.nan
        else:
            home_wpct.iloc[i] = home_win.iloc[:i][mask].mean()
            away_wpct.iloc[i] = away_win.iloc[:i][mask].mean()

    return home_wpct, away_wpct


def compute_rest_days(games: pd.DataFrame) -> pd.Series:
    """Days since last game for each row (prior game in sorted order)."""
    dates = pd.to_datetime(games["game_date"])
    rest = dates.diff().dt.days.fillna(7).clip(upper=14)
    return rest.astype(int)


def compute_features_for_team(
    team_df: pd.DataFrame, alpha: float
) -> list[dict]:
    """
    Given all games for a single team (sorted by date), compute EWMA features
    that represent the team state BEFORE each game (shift by 1 row).
    """
    team_df = team_df.sort_values("game_date").reset_index(drop=True)

    # EWMA — shift(1) so we use only past data for each game's feature row
    ewma_vals: dict[str, pd.Series] = {}
    for col in EWMA_COLS:
        series = team_df[col].astype(float)
        ewma_vals[col] = (
            series.ewm(alpha=alpha, adjust=False)
            .mean()
            .shift(1)  # prevent look-ahead: feature for game i = EWMA of games 0..i-1
        )

    rest = compute_rest_days(team_df)
    home_wpct, away_wpct = compute_rolling_win_pct(team_df, window=30)

    records = []
    for i, row in team_df.iterrows():
        rec: dict = {
            "team_id":  row["team_id"],
            "as_of_date": row["game_date"],
            "rest_days": int(rest.iloc[i]),
            "home_win_pct_30d": home_wpct.iloc[i],
            "away_win_pct_30d": away_wpct.iloc[i],
        }
        for raw_col, feat_col in EWMA_FEATURE_MAP.items():
            val = ewma_vals[raw_col].iloc[i]
            rec[feat_col] = float(val) if not np.isnan(val) else None
        records.append(rec)

    return records


def upsert_features(conn: sqlite3.Connection, records: list[dict]) -> None:
    if not records:
        return
    conn.executemany(
        """INSERT OR REPLACE INTO rolling_features (
            team_id, as_of_date,
            ewma_runs, ewma_obp, ewma_slg, ewma_woba, ewma_k_pct, ewma_bb_pct,
            ewma_starter_era, ewma_starter_fip, ewma_starter_whip, ewma_starter_k9,
            ewma_bullpen_era,
            rest_days, home_win_pct_30d, away_win_pct_30d
        ) VALUES (
            :team_id, :as_of_date,
            :ewma_runs, :ewma_obp, :ewma_slg, :ewma_woba, :ewma_k_pct, :ewma_bb_pct,
            :ewma_starter_era, :ewma_starter_fip, :ewma_starter_whip, :ewma_starter_k9,
            :ewma_bullpen_era,
            :rest_days, :home_win_pct_30d, :away_win_pct_30d
        )""",
        records,
    )
    conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    args = parser.parse_args()

    conn = get_connection()
    log.info("Loading raw team stats (season=%s, alpha=%.3f)…", args.season, args.alpha)
    stats_df = load_team_stats(conn, args.season)

    if stats_df.empty:
        log.warning("No raw stats found. Run 02_etl_pipeline.py first.")
        conn.close()
        return

    all_records: list[dict] = []
    for team_id, grp in stats_df.groupby("team_id"):
        log.info("Computing EWMA features for %s (%d games)", team_id, len(grp))
        records = compute_features_for_team(grp, args.alpha)
        all_records.extend(records)

    upsert_features(conn, all_records)
    log.info("Wrote %d feature rows to rolling_features", len(all_records))
    conn.close()


if __name__ == "__main__":
    main()
