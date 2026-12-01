"""Profile the landed database and save the findings as reports.

Run it from the project root, after `python -m claim_severity.source_systems`:

    python -m claim_severity.profiling
"""

import logging
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pandas as pd

from claim_severity.config import load_settings
from claim_severity.logging_setup import setup_logging
from claim_severity.profiling.checks import build_checks, run_checks
from claim_severity.profiling.columns import profile_tables
from claim_severity.source_systems.landing import LANDING_TABLES

logger = logging.getLogger(__name__)

REPORT_FOLDER = "data_quality"


def open_read_only(database: Path) -> sqlite3.Connection:
    """Open the database so nothing can change it, and never create an empty one by mistake."""
    if not database.is_file():
        raise FileNotFoundError(
            f"No database at {database}. Run `python -m claim_severity.source_systems` first."
        )
    return sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)


def profile_database(database: Path, reports_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the column profile and run every check, save both as CSV, log what failed."""
    with closing(open_read_only(database)) as connection:
        profile = profile_tables(connection, LANDING_TABLES)
        checks = run_checks(connection, build_checks(connection))
    out = reports_dir / REPORT_FOLDER
    out.mkdir(parents=True, exist_ok=True)
    profile.to_csv(out / "column_profile.csv", index=False)
    checks.to_csv(out / "checks.csv", index=False)

    failed = checks[checks["failing_rows"] > 0]
    logger.info(
        "Profiled %d columns; %d of %d checks found problems",
        len(profile),
        len(failed),
        len(checks),
    )
    for check in failed.itertuples():
        logger.warning(
            "%-42s %8s rows  (%.2f%%)", check.check, f"{check.failing_rows:,}", check.failing_pct
        )
    logger.info("Reports saved in %s", out)
    return profile, checks


def main() -> None:
    """Entry point: configure logging, profile the database, report how long it took."""
    setup_logging()
    started = time.perf_counter()
    paths = load_settings().paths
    try:
        profile_database(paths.database, paths.reports)
    except FileNotFoundError as err:
        logger.error("%s", err)
        raise SystemExit(1) from err
    logger.info("Done in %.1f seconds", time.perf_counter() - started)
