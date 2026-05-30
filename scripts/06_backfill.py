"""
One-time historical data backfill.

Populates the database with multiple seasons of game history before the
daily cron takes over. Slow (~15-30 min for 6 seasons) due to Baseball
Reference rate limiting; pybaseball's disk cache avoids re-downloading
if you rerun.

Usage:
    python scripts/06_backfill.py                    # 2019-2024 (default)
    python scripts/06_backfill.py --start 2021       # 2021-2024
    python scripts/06_backfill.py --year 2023        # single season
    python scripts/06_backfill.py --start 2019 --end 2025  # full range
"""

import argparse
import importlib.util
import logging
import os
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_etl():
    """Import 02_etl_pipeline as a module without renaming the file."""
    spec = importlib.util.spec_from_file_location(
        "etl_pipeline",
        os.path.join(_HERE, "02_etl_pipeline.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=2019, help="First season year")
    parser.add_argument("--end",   type=int, default=2024, help="Last season year (inclusive)")
    parser.add_argument("--year",  type=int,               help="Single year shortcut")
    args = parser.parse_args()

    start_year = args.year if args.year else args.start
    end_year   = args.year if args.year else args.end

    # Enable pybaseball disk cache to avoid hammering Baseball Reference
    try:
        from pybaseball import cache as pb_cache
        pb_cache.enable()
        log.info("pybaseball cache enabled")
    except Exception:
        log.warning("Could not enable pybaseball cache")

    etl = load_etl()
    conn = etl.get_connection()

    grand_total = 0
    for yr in range(start_year, end_year + 1):
        log.info("══════════════════════════════")
        log.info("Backfilling season %d…", yr)
        n = etl.ingest_year(yr, conn)
        grand_total += n
        log.info("Season %d complete — %d rows (cumulative: %d)", yr, n, grand_total)

    conn.close()
    log.info("══════════════════════════════")
    log.info("Backfill done. %d total team-game rows written.", grand_total)
    log.info("Next: python scripts/03_features.py && python scripts/04_train.py")


if __name__ == "__main__":
    main()
