"""
Daily inference engine — runs at 10:00 AM ET before game time.

Pipeline:
1. Load today's games from the games table (inserted by ETL)
2. Load latest rolling_features for each participating team
3. Compute differentials and pass through XGBoost → P(home wins)
4. Load market implied probabilities from market_odds
5. Compute edge and Kelly fraction
6. Write recommendations to the predictions table
7. Print a ranked summary to stdout

Usage:
    python scripts/05_inference.py [--date YYYY-MM-DD] [--min-edge 0.03]

Kelly Criterion:
    f* = (p * (b+1) - 1) / b
    where p = model probability, b = decimal odds - 1
    We apply a 25% fractional Kelly for risk management.
"""

import argparse
import json
import logging
import os
import sqlite3
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DB_PATH     = os.path.join(os.path.dirname(__file__), "..", "data", "mlbetsgo.db")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH  = os.path.join(MODELS_DIR, "xgb_model.ubj")
FEAT_PATH   = os.path.join(MODELS_DIR, "feature_cols.json")

KELLY_FRACTION = 0.25   # fractional Kelly multiplier
MAX_KELLY      = 0.05   # cap single-game exposure at 5% of bankroll


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def load_model() -> tuple[XGBClassifier, list[str]]:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run 04_train.py first.")
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    with open(FEAT_PATH) as f:
        feature_cols = json.load(f)
    log.info("Model loaded from %s", MODEL_PATH)
    return model, feature_cols


def load_todays_games(conn: sqlite3.Connection, game_date: str) -> pd.DataFrame:
    query = """
    SELECT game_id, home_team, away_team, home_starter, away_starter
    FROM games
    WHERE game_date = ?
    """
    df = pd.read_sql_query(query, conn, params=(game_date,))
    log.info("Found %d games for %s", len(df), game_date)
    return df


def load_features_for_teams(
    conn: sqlite3.Connection, teams: list[str], game_date: str
) -> pd.DataFrame:
    """
    For each team, get the most recent rolling_features row on or before game_date.
    This respects the pipeline ordering: features must exist before inference runs.
    """
    placeholders = ",".join("?" * len(teams))
    query = f"""
    SELECT rf.*
    FROM rolling_features rf
    INNER JOIN (
        SELECT team_id, MAX(as_of_date) AS max_date
        FROM rolling_features
        WHERE team_id IN ({placeholders})
          AND as_of_date <= ?
        GROUP BY team_id
    ) latest ON rf.team_id = latest.team_id AND rf.as_of_date = latest.max_date
    """
    return pd.read_sql_query(query, conn, params=(*teams, game_date))


def american_to_decimal(ml: int) -> float:
    if ml > 0:
        return (ml / 100) + 1
    else:
        return (100 / abs(ml)) + 1


def american_to_implied(ml: int) -> float:
    if ml > 0:
        return 100 / (ml + 100)
    else:
        return abs(ml) / (abs(ml) + 100)


def kelly(p: float, decimal_odds: float) -> float:
    """Full Kelly fraction."""
    b = decimal_odds - 1
    if b <= 0:
        return 0.0
    f = (p * (b + 1) - 1) / b
    return max(0.0, f)


def add_differentials(row: pd.Series) -> dict:
    return {
        "diff_runs":        row.get("home_ewma_runs", np.nan)        - row.get("away_ewma_runs", np.nan),
        "diff_obp":         row.get("home_ewma_obp", np.nan)         - row.get("away_ewma_obp", np.nan),
        "diff_slg":         row.get("home_ewma_slg", np.nan)         - row.get("away_ewma_slg", np.nan),
        "diff_woba":        row.get("home_ewma_woba", np.nan)        - row.get("away_ewma_woba", np.nan),
        "diff_starter_era": row.get("home_ewma_starter_era", np.nan) - row.get("away_ewma_starter_era", np.nan),
        "diff_starter_fip": row.get("home_ewma_starter_fip", np.nan) - row.get("away_ewma_starter_fip", np.nan),
        "diff_bullpen_era": row.get("home_ewma_bullpen_era", np.nan) - row.get("away_ewma_bullpen_era", np.nan),
    }


def build_feature_row(
    home_feat: pd.Series, away_feat: pd.Series
) -> dict:
    row: dict = {}
    feat_cols = [
        "ewma_runs", "ewma_obp", "ewma_slg", "ewma_woba", "ewma_k_pct", "ewma_bb_pct",
        "ewma_starter_era", "ewma_starter_fip", "ewma_starter_whip",
        "ewma_starter_k9", "ewma_bullpen_era", "rest_days",
        "home_win_pct_30d", "away_win_pct_30d",
    ]
    for col in feat_cols:
        row[f"home_{col}"] = home_feat.get(col, np.nan)
        row[f"away_{col}"] = away_feat.get(col, np.nan)
    diffs = add_differentials(pd.Series(row))
    row.update(diffs)
    return row


def load_market_odds(conn: sqlite3.Connection, game_ids: list[str]) -> pd.DataFrame:
    """Return best (lowest-vig) moneyline per game_id."""
    if not game_ids:
        return pd.DataFrame()
    placeholders = ",".join("?" * len(game_ids))
    query = f"""
    SELECT game_id, home_ml, away_ml
    FROM market_odds
    WHERE game_id IN ({placeholders})
    ORDER BY game_id, abs(home_ml) + abs(away_ml)
    """
    df = pd.read_sql_query(query, conn, params=game_ids)
    # Keep only the lowest-vig (tightest) line per game
    return df.groupby("game_id").first().reset_index()


def run_inference(
    games_df: pd.DataFrame,
    features_df: pd.DataFrame,
    odds_df: pd.DataFrame,
    model: XGBClassifier,
    feature_cols: list[str],
    min_edge: float,
) -> list[dict]:
    feat_index = features_df.set_index("team_id")
    odds_index = odds_df.set_index("game_id") if not odds_df.empty else pd.DataFrame()

    results = []
    for _, game in games_df.iterrows():
        game_id   = game["game_id"]
        home_team = game["home_team"]
        away_team = game["away_team"]

        if home_team not in feat_index.index or away_team not in feat_index.index:
            log.warning("Missing features for %s or %s — skipping %s",
                        home_team, away_team, game_id)
            continue

        home_feat = feat_index.loc[home_team]
        away_feat = feat_index.loc[away_team]
        feat_row = build_feature_row(home_feat, away_feat)

        X = pd.DataFrame([feat_row])[feature_cols]
        if X.isnull().any().any():
            log.warning("NaN features for %s — model may extrapolate", game_id)

        home_win_prob = float(model.predict_proba(X)[0, 1])

        # Market implied probability
        implied_home = None
        kelly_frac   = None
        recommended  = "PASS"

        if not odds_index.empty and game_id in odds_index.index:
            row_odds = odds_index.loc[game_id]
            home_ml  = int(row_odds["home_ml"])
            away_ml  = int(row_odds["away_ml"])
            implied_home_raw  = american_to_implied(home_ml)
            implied_away_raw  = american_to_implied(away_ml)
            total_implied     = implied_home_raw + implied_away_raw
            implied_home      = implied_home_raw / total_implied  # de-vigged
            implied_away      = implied_away_raw / total_implied

            edge_home = home_win_prob - implied_home
            edge_away = (1 - home_win_prob) - implied_away

            if edge_home >= min_edge:
                dec_odds   = american_to_decimal(home_ml)
                raw_kelly  = kelly(home_win_prob, dec_odds)
                kelly_frac = min(raw_kelly * KELLY_FRACTION, MAX_KELLY)
                recommended = "HOME"
            elif edge_away >= min_edge:
                dec_odds   = american_to_decimal(away_ml)
                raw_kelly  = kelly(1 - home_win_prob, dec_odds)
                kelly_frac = min(raw_kelly * KELLY_FRACTION, MAX_KELLY)
                recommended = "AWAY"

        edge = None
        if implied_home is not None:
            edge = home_win_prob - implied_home

        results.append({
            "game_id":       game_id,
            "home_team":     home_team,
            "away_team":     away_team,
            "home_win_prob": round(home_win_prob, 4),
            "implied_home":  round(implied_home, 4) if implied_home else None,
            "edge":          round(edge, 4) if edge is not None else None,
            "kelly_fraction": round(kelly_frac, 4) if kelly_frac else None,
            "recommended_bet": recommended,
        })

    return results


def save_predictions(
    conn: sqlite3.Connection,
    results: list[dict],
    model_version: str,
) -> None:
    created_at = datetime.now(timezone.utc).isoformat()
    conn.executemany(
        """INSERT OR REPLACE INTO predictions
           (game_id, model_version, home_win_prob, implied_home,
            edge, kelly_fraction, recommended_bet, created_at)
           VALUES (:game_id, :model_version, :home_win_prob, :implied_home,
                   :edge, :kelly_fraction, :recommended_bet, :created_at)""",
        [{**r, "model_version": model_version, "created_at": created_at} for r in results],
    )
    conn.commit()


def print_summary(results: list[dict], min_edge: float) -> None:
    bets = [r for r in results if r["recommended_bet"] != "PASS"]
    passes = [r for r in results if r["recommended_bet"] == "PASS"]

    print(f"\n{'='*70}")
    print(f"  MLB PREDICTIONS — {date.today().isoformat()}")
    print(f"{'='*70}")
    print(f"  Games analyzed: {len(results)}")
    print(f"  +EV bets found: {len(bets)}  (min edge threshold: {min_edge*100:.1f}%)")
    print(f"{'='*70}")

    if bets:
        print(f"\n  {'GAME':<22} {'BET':>5} {'MODEL':>7} {'IMPLIED':>8} {'EDGE':>7} {'KELLY':>7}")
        print(f"  {'-'*22} {'-'*5} {'-'*7} {'-'*8} {'-'*7} {'-'*7}")
        for r in sorted(bets, key=lambda x: -(x["edge"] or 0)):
            game_label = f"{r['away_team']} @ {r['home_team']}"
            imp = f"{r['implied_home']*100:.1f}%" if r["implied_home"] else "  N/A"
            edg = f"{r['edge']*100:+.1f}%"        if r["edge"] is not None else "  N/A"
            kel = f"{r['kelly_fraction']*100:.1f}%" if r["kelly_fraction"] else "  N/A"
            print(f"  {game_label:<22} {r['recommended_bet']:>5} {r['home_win_prob']*100:>6.1f}% {imp:>8} {edg:>7} {kel:>7}")

    if passes:
        print(f"\n  PASS ({len(passes)} games — edge below {min_edge*100:.1f}% threshold)")

    print(f"\n{'='*70}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date",     default=None, help="YYYY-MM-DD (default: today)")
    parser.add_argument("--min-edge", type=float, default=0.03,
                        help="Minimum edge to recommend a bet (default: 0.03)")
    args = parser.parse_args()

    game_date = args.date or date.today().isoformat()

    model, feature_cols = load_model()
    conn = get_connection()

    games_df = load_todays_games(conn, game_date)
    if games_df.empty:
        log.info("No games found for %s. Make sure ETL ran first.", game_date)
        conn.close()
        return

    all_teams = list(set(games_df["home_team"].tolist() + games_df["away_team"].tolist()))
    features_df = load_features_for_teams(conn, all_teams, game_date)
    odds_df     = load_market_odds(conn, games_df["game_id"].tolist())

    results = run_inference(games_df, features_df, odds_df, model, feature_cols, args.min_edge)

    model_version = os.path.basename(MODEL_PATH)
    save_predictions(conn, results, model_version)
    conn.close()

    print_summary(results, args.min_edge)
    write_picks_markdown(results, game_date, args.min_edge)
    write_github_summary(results, game_date)


def write_picks_markdown(results: list[dict], game_date: str, min_edge: float) -> None:
    """Write a human-readable picks file viewable on GitHub mobile."""
    picks_dir = os.path.join(os.path.dirname(__file__), "..", "picks")
    os.makedirs(picks_dir, exist_ok=True)

    bets  = [r for r in results if r["recommended_bet"] != "PASS"]
    passs = [r for r in results if r["recommended_bet"] == "PASS"]

    lines = [
        f"# MLB Picks — {game_date}",
        "",
        f"**{len(bets)} +EV bets** across {len(results)} games "
        f"(edge threshold: {min_edge*100:.0f}%)",
        "",
    ]

    if bets:
        lines += [
            "## +EV Bets",
            "",
            "| Game | Bet | Model% | Market% | Edge | Kelly |",
            "|------|-----|--------|---------|------|-------|",
        ]
        for r in sorted(bets, key=lambda x: -(x["edge"] or 0)):
            side   = r["recommended_bet"]
            team   = r["home_team"] if side == "HOME" else r["away_team"]
            game   = f"{r['away_team']} @ {r['home_team']}"
            model_ = (f"{r['home_win_prob']*100:.1f}%"
                      if side == "HOME"
                      else f"{(1-r['home_win_prob'])*100:.1f}%")
            imp_   = f"{r['implied_home']*100:.1f}%" if r["implied_home"] else "—"
            edge_  = f"{r['edge']*100:+.1f}%"        if r["edge"] is not None else "—"
            kel_   = f"{r['kelly_fraction']*100:.1f}%" if r["kelly_fraction"] else "—"
            lines.append(f"| {game} | **{side} ({team})** | {model_} | {imp_} | {edge_} | {kel_} |")
        lines.append("")
    else:
        lines += ["## No +EV Bets Today", ""]

    if passs:
        lines += [
            "## All Other Games (PASS)",
            "",
            "| Game | P(Home Win) |",
            "|------|-------------|",
        ]
        for r in passs:
            lines.append(
                f"| {r['away_team']} @ {r['home_team']} | {r['home_win_prob']*100:.1f}% |"
            )
        lines.append("")

    lines += [
        "---",
        "*25% fractional Kelly · max 5% of bankroll per game*  ",
        f"*Generated by MLBetsGo — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}*",
    ]

    content = "\n".join(lines) + "\n"

    dated_path  = os.path.join(picks_dir, f"{game_date}.md")
    latest_path = os.path.join(picks_dir, "latest.md")

    for path in (dated_path, latest_path):
        with open(path, "w") as f:
            f.write(content)

    log.info("Picks written to %s", dated_path)


def write_github_summary(results: list[dict], game_date: str) -> None:
    """Write to GitHub Actions step summary ($GITHUB_STEP_SUMMARY) if available."""
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return

    bets = [r for r in results if r["recommended_bet"] != "PASS"]
    lines = [
        f"## ⚾ MLB Picks — {game_date}",
        "",
        f"**{len(bets)} +EV bets** | {len(results)} games analyzed",
        "",
    ]
    if bets:
        lines += [
            "| Game | Side | Model% | Edge | Kelly |",
            "|------|------|--------|------|-------|",
        ]
        for r in sorted(bets, key=lambda x: -(x["edge"] or 0)):
            side = r["recommended_bet"]
            team = r["home_team"] if side == "HOME" else r["away_team"]
            model_ = (f"{r['home_win_prob']*100:.1f}%"
                      if side == "HOME"
                      else f"{(1-r['home_win_prob'])*100:.1f}%")
            edge_ = f"{r['edge']*100:+.1f}%" if r["edge"] is not None else "—"
            kel_  = f"{r['kelly_fraction']*100:.1f}%" if r["kelly_fraction"] else "—"
            lines.append(f"| {r['away_team']} @ {r['home_team']} | **{side} ({team})** | {model_} | {edge_} | {kel_} |")
    else:
        lines.append("No +EV bets found today.")

    with open(summary_path, "a") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
