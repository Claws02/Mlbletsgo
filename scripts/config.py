"""
Shared configuration and path constants.
All scripts import from here instead of hardcoding paths.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR   = ROOT / "data"
MODELS_DIR = ROOT / "models"
DB_PATH    = DATA_DIR / "mlbetsgo.db"
MODEL_PATH = MODELS_DIR / "xgb_model.ubj"
FEAT_PATH  = MODELS_DIR / "feature_cols.json"
EVAL_PATH  = MODELS_DIR / "eval_metrics.json"

# EWMA decay — higher = more weight on recent games
EWMA_ALPHA = float(os.getenv("EWMA_ALPHA", "0.25"))

# Kelly risk management
KELLY_FRACTION = float(os.getenv("KELLY_FRACTION", "0.25"))
MAX_KELLY_BET  = float(os.getenv("MAX_KELLY_BET", "0.05"))

# Minimum model-vs-market edge to flag a bet
MIN_EDGE = float(os.getenv("MIN_EDGE", "0.03"))
