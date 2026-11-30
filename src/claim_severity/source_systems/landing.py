"""Land the raw CSV exports in the SQLite database exactly as received.

Landing means copying, not fixing: every value is stored as text, just as it was written
in the file, so "N/A", "$12,500.00" and duplicate rows all arrive untouched. Only a truly
empty field becomes NULL. Cleaning happens later, where it can be checked and graded.
"""

import logging
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# The tables that go into the database. Adjuster notes go to the document store instead.
LANDING_TABLES = ["policies", "claims", "claimants", "reserves", "payments", "loss_history"]


def read_raw_csv(csv_path: Path) -> pd.DataFrame:
    """Read a CSV with every value as text. Only an empty field counts as missing."""
    return pd.read_csv(
        csv_path,
        dtype=str,  # "007" stays "007", "$1,200.00" stays text
        keep_default_na=False,  # don't let pandas turn "N/A", "NULL" or "None" into blanks
        na_values=[""],  # ...but a field with nothing in it is a real blank
    )


def land_table(
    connection: sqlite3.Connection, csv_path: Path, table_name: str, loaded_at: str
) -> int:
    """Copy one CSV into a database table of the same name, plus where and when it came from."""
    rows = read_raw_csv(csv_path).assign(_source_file=csv_path.name, _loaded_at=loaded_at)
    rows.to_sql(table_name, connection, if_exists="replace", index=False)
    return len(rows)


def land_raw_files(raw_dir: Path, database: Path) -> dict[str, int]:
    """Land every raw export in the database. Safe to re-run: each table is replaced."""
    missing = [name for name in LANDING_TABLES if not (raw_dir / f"{name}.csv").is_file()]
    if missing:
        raise FileNotFoundError(
            f"No raw export for {missing} in {raw_dir}. "
            "Run `python -m claim_severity.data_generation` first."
        )
    database.parent.mkdir(parents=True, exist_ok=True)
    loaded_at = datetime.now(UTC).isoformat(timespec="seconds")  # one stamp for the whole load
    counts = {}
    with (
        closing(sqlite3.connect(database)) as connection,  # always close the file at the end
        connection,  # one transaction: every table lands, or none do
    ):
        for name in LANDING_TABLES:
            counts[name] = land_table(connection, raw_dir / f"{name}.csv", name, loaded_at)
            logger.info("Landed %-12s %9s rows", name, f"{counts[name]:,}")
    return counts
