"""
Train an XGBoost binary classifier to predict P(home team wins).

Training protocol:
  - Features: 15-variable EWMA frame (home & away differentials + raw values)
  - Train set: 2019–2024
  - Test set:  2025
  - Metric: Log Loss (binary cross-entropy) — optimizes probability calibration
  - No time-series shuffling

Outputs:
  models/xgb_model.ubj   — serialized XGBoost booster
  models/feature_cols.json — ordered feature column names
  models/eval_metrics.json — hold-out evaluation results

Usage:
    python scripts/04_train.py [--train-end 2024] [--test-year 2025]
"""

import argparse
import json
import logging
import os
import sqlite3

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DB_PATH    = os.path.join(os.path.dirname(__file__), "..", "data", "mlbetsgo.db")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH  = os.path.join(MODELS_DIR, "xgb_model.ubj")
FEAT_PATH   = os.path.join(MODELS_DIR, "feature_cols.json")
EVAL_PATH   = os.path.join(MODELS_DIR, "eval_metrics.json")


FEATURE_COLS = [
    # Home team EWMA features
    "home_ewma_runs", "home_ewma_obp", "home_ewma_slg", "home_ewma_woba",
    "home_ewma_k_pct", "home_ewma_bb_pct",
    "home_ewma_starter_era", "home_ewma_starter_fip", "home_ewma_starter_whip",
    "home_ewma_starter_k9", "home_ewma_bullpen_era",
    "home_rest_days", "home_home_win_pct_30d",
    # Away team EWMA features
    "away_ewma_runs", "away_ewma_obp", "away_ewma_slg", "away_ewma_woba",
    "away_ewma_k_pct", "away_ewma_bb_pct",
    "away_ewma_starter_era", "away_ewma_starter_fip", "away_ewma_starter_whip",
    "away_ewma_starter_k9", "away_ewma_bullpen_era",
    "away_rest_days", "away_away_win_pct_30d",
    # Differentials (home − away): distill the key signals for the tree
    "diff_runs", "diff_obp", "diff_slg", "diff_woba",
    "diff_starter_era", "diff_starter_fip", "diff_bullpen_era",
]

TARGET_COL = "home_win"


def get_connection() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH)


def build_training_frame(conn: sqlite3.Connection) -> pd.DataFrame:
    """
    JOIN games × rolling_features (home & away) to produce a flat DataFrame
    where each row is one completed game.
    """
    query = """
    SELECT
        g.game_id,
        g.game_date,
        g.season,
        g.home_win,
        -- Home team features
        h.ewma_runs          AS home_ewma_runs,
        h.ewma_obp           AS home_ewma_obp,
        h.ewma_slg           AS home_ewma_slg,
        h.ewma_woba          AS home_ewma_woba,
        h.ewma_k_pct         AS home_ewma_k_pct,
        h.ewma_bb_pct        AS home_ewma_bb_pct,
        h.ewma_starter_era   AS home_ewma_starter_era,
        h.ewma_starter_fip   AS home_ewma_starter_fip,
        h.ewma_starter_whip  AS home_ewma_starter_whip,
        h.ewma_starter_k9    AS home_ewma_starter_k9,
        h.ewma_bullpen_era   AS home_ewma_bullpen_era,
        h.rest_days          AS home_rest_days,
        h.home_win_pct_30d   AS home_home_win_pct_30d,
        -- Away team features
        a.ewma_runs          AS away_ewma_runs,
        a.ewma_obp           AS away_ewma_obp,
        a.ewma_slg           AS away_ewma_slg,
        a.ewma_woba          AS away_ewma_woba,
        a.ewma_k_pct         AS away_ewma_k_pct,
        a.ewma_bb_pct        AS away_ewma_bb_pct,
        a.ewma_starter_era   AS away_ewma_starter_era,
        a.ewma_starter_fip   AS away_ewma_starter_fip,
        a.ewma_starter_whip  AS away_ewma_starter_whip,
        a.ewma_starter_k9    AS away_ewma_starter_k9,
        a.ewma_bullpen_era   AS away_ewma_bullpen_era,
        a.rest_days          AS away_rest_days,
        a.away_win_pct_30d   AS away_away_win_pct_30d
    FROM games g
    JOIN rolling_features h ON h.team_id = g.home_team AND h.as_of_date = g.game_date
    JOIN rolling_features a ON a.team_id = g.away_team AND a.as_of_date = g.game_date
    WHERE g.home_win IS NOT NULL
    ORDER BY g.game_date
    """
    return pd.read_sql_query(query, conn)


def add_differentials(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["diff_runs"]        = df["home_ewma_runs"]       - df["away_ewma_runs"]
    df["diff_obp"]         = df["home_ewma_obp"]        - df["away_ewma_obp"]
    df["diff_slg"]         = df["home_ewma_slg"]        - df["away_ewma_slg"]
    df["diff_woba"]        = df["home_ewma_woba"]       - df["away_ewma_woba"]
    df["diff_starter_era"] = df["home_ewma_starter_era"] - df["away_ewma_starter_era"]
    df["diff_starter_fip"] = df["home_ewma_starter_fip"] - df["away_ewma_starter_fip"]
    df["diff_bullpen_era"] = df["home_ewma_bullpen_era"] - df["away_ewma_bullpen_era"]
    return df


def split_data(
    df: pd.DataFrame, train_end_year: int, test_year: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    train = df[df["season"] <= train_end_year].copy()
    test  = df[df["season"] == test_year].copy()

    # Drop rows with any NaN in features (early-season games before EWMA warms up)
    train = train.dropna(subset=FEATURE_COLS)
    test  = test.dropna(subset=FEATURE_COLS)

    X_train = train[FEATURE_COLS]
    y_train = train[TARGET_COL].astype(int)
    X_test  = test[FEATURE_COLS]
    y_test  = test[TARGET_COL].astype(int)

    log.info("Train: %d games | Test: %d games", len(X_train), len(X_test))
    return X_train, X_test, y_train, y_test


def train(
    X_train: pd.DataFrame, y_train: pd.Series
) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,  # prevents over-fitting small leaf nodes
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train)],
        verbose=False,
    )
    log.info("Model trained with %d estimators", model.n_estimators)
    return model


def evaluate(
    model: XGBClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "log_loss":     round(log_loss(y_test, probs), 5),
        "roc_auc":      round(roc_auc_score(y_test, probs), 5),
        "accuracy":     round(accuracy_score(y_test, preds), 5),
        "brier_score":  round(brier_score_loss(y_test, probs), 5),
        "n_test":       len(y_test),
        "home_win_rate": round(float(y_test.mean()), 5),
    }
    log.info("Eval → log_loss=%.5f | AUC=%.5f | acc=%.5f",
             metrics["log_loss"], metrics["roc_auc"], metrics["accuracy"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-end", type=int, default=2024)
    parser.add_argument("--test-year", type=int, default=2025)
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    conn = get_connection()

    log.info("Building training frame…")
    df = build_training_frame(conn)
    conn.close()

    if df.empty:
        log.error("No data returned. Run ETL and feature scripts first.")
        return

    df = add_differentials(df)
    X_train, X_test, y_train, y_test = split_data(df, args.train_end, args.test_year)

    if len(X_train) == 0:
        log.error("Training set is empty.")
        return

    model = train(X_train, y_train)

    metrics: dict = {}
    if len(X_test) > 0:
        metrics = evaluate(model, X_test, y_test)
    else:
        log.warning("Test set is empty — no evaluation metrics")

    model.save_model(MODEL_PATH)
    log.info("Model saved to %s", MODEL_PATH)

    with open(FEAT_PATH, "w") as f:
        json.dump(FEATURE_COLS, f, indent=2)

    metrics["train_end_year"] = args.train_end
    metrics["test_year"] = args.test_year
    with open(EVAL_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    log.info("Eval metrics saved to %s", EVAL_PATH)


if __name__ == "__main__":
    main()
