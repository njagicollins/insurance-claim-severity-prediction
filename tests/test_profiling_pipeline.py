"""Tests for the profiling command: it reports on the database and never changes it."""

import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from claim_severity.profiling.checks import CHECK_RESULT_COLUMNS
from claim_severity.profiling.columns import PROFILE_COLUMNS
from claim_severity.profiling.pipeline import REPORT_FOLDER, open_read_only, profile_database

# One row per landed table, with the columns the checks read. One payment is an orphan.
TINY_TABLES = {
    "policies": {"policy_id": ["POL-1"], "employee_count": ["12"]},
    "claims": {
        "claim_id": ["CLM-1"],
        "policy_id": ["POL-1"],
        "loss_date": ["2023-01-01"],
        "report_date": ["2023-01-05"],
        "close_date": [None],
    },
    "claimants": {"claimant_id": ["CLT-1"], "claim_id": ["CLM-1"], "age_at_loss": ["41"]},
    "reserves": {"reserve_id": ["RES-1"], "claim_id": ["CLM-1"]},
    "payments": {"payment_id": ["PAY-1"], "claim_id": ["CLM-9"], "amount": ["10.00"]},
    "loss_history": {"policy_id": ["POL-1"]},
}


@pytest.fixture
def database(tmp_path):
    """A small database file holding all six landed tables."""
    path = tmp_path / "claims.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        for name, columns in TINY_TABLES.items():
            pd.DataFrame(columns).to_sql(name, connection, index=False)
    return path


def test_reports_are_saved_as_csv(database, tmp_path):
    profile_database(database, tmp_path / "reports")
    folder = tmp_path / "reports" / REPORT_FOLDER
    profile = pd.read_csv(folder / "column_profile.csv")
    checks = pd.read_csv(folder / "checks.csv")
    assert list(profile.columns) == PROFILE_COLUMNS
    assert list(checks.columns) == CHECK_RESULT_COLUMNS
    orphans = checks.loc[checks["check"] == "payments.orphan_claim_id", "failing_rows"]
    assert orphans.item() == 1


def test_profiling_leaves_the_database_untouched(database, tmp_path):
    before = database.read_bytes()
    profile_database(database, tmp_path / "reports")
    assert database.read_bytes() == before


def test_the_connection_refuses_to_write(database):
    with closing(open_read_only(database)) as connection, pytest.raises(sqlite3.OperationalError):
        connection.execute("DELETE FROM policies")


def test_a_missing_database_is_an_error_not_a_new_empty_file(tmp_path):
    missing = tmp_path / "claims.db"
    with pytest.raises(FileNotFoundError, match="source_systems"):
        profile_database(missing, tmp_path / "reports")
    assert not missing.exists()
