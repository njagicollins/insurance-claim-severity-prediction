"""Load the raw exports into the source systems: tables into SQLite, notes into documents.

Run it from the project root, after `python -m claim_severity.data_generation`:

    python -m claim_severity.source_systems
"""

import logging
import time

from claim_severity.config import Paths, load_settings
from claim_severity.logging_setup import setup_logging
from claim_severity.source_systems.documents import store_notes
from claim_severity.source_systems.landing import land_raw_files

logger = logging.getLogger(__name__)


def load_source_systems(paths: Paths) -> dict[str, int]:
    """Land the six tables in the database and the notes in the document store."""
    counts = land_raw_files(paths.raw_data, paths.database)
    counts["notes"] = store_notes(paths.raw_data / "notes.csv", paths.documents)
    return counts


def main() -> None:
    """Entry point: configure logging, load everything, report how long it took."""
    setup_logging()
    started = time.perf_counter()
    try:
        load_source_systems(load_settings().paths)
    except FileNotFoundError as err:
        logger.error("%s", err)  # a clear one-line message instead of a long traceback
        raise SystemExit(1) from err  # exit code 1 tells scripts and CI that it failed
    logger.info("Done in %.1f seconds", time.perf_counter() - started)
