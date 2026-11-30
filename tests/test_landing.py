"""Fire drills for landing: raw exports arrive in the database exactly as written."""

import sqlite3
from contextlib import closing

import pytest

from claim_severity.source_systems.landing import LANDING_TABLES, land_raw_files

# A tiny export with the kinds of mess the real one has.
MESSY_POLICIES = (
    "policy_id,state,employee_count,annual_premium\n"
    'POL-000001,N/A,007,"$1,200.00"\n'  # placeholder, leading zero, money text
    "POL-000002,,12,950.5\n"  # an empty field
    "POL-000002,,12,950.5\n"  # an exact duplicate
)


@pytest.fixture
def raw_dir(tmp_path):
    """A raw folder with the messy policies file and a one-line file for every other table."""
    folder = tmp_path / "raw"
    folder.mkdir()
    for name in LANDING_TABLES:
        (folder / f"{name}.csv").write_text("id,value\n1,a\n", encoding="utf-8")
    (folder / "policies.csv").write_text(MESSY_POLICIES, encoding="utf-8")
    return folder


def rows(database, sql):
    """Run one query and return its rows (closing the database file afterwards)."""
    with closing(sqlite3.connect(database)) as connection:
        return connection.execute(sql).fetchall()


def test_every_table_is_landed(raw_dir, tmp_path):
    database = tmp_path / "claims.db"
    counts = land_raw_files(raw_dir, database)
    assert set(counts) == set(LANDING_TABLES)
    assert counts["policies"] == 3  # the duplicate is kept


def test_values_arrive_exactly_as_written(raw_dir, tmp_path):
    database = tmp_path / "claims.db"
    land_raw_files(raw_dir, database)
    first = rows(database, "SELECT state, employee_count, annual_premium FROM policies LIMIT 1")
    assert first == [("N/A", "007", "$1,200.00")]  # nothing "fixed" on the way in


def test_only_empty_fields_become_null(raw_dir, tmp_path):
    database = tmp_path / "claims.db"
    land_raw_files(raw_dir, database)
    assert rows(database, "SELECT COUNT(*) FROM policies WHERE state IS NULL") == [(2,)]


def test_every_column_is_stored_as_text(raw_dir, tmp_path):
    database = tmp_path / "claims.db"
    land_raw_files(raw_dir, database)
    types = rows(database, "SELECT DISTINCT typeof(employee_count) FROM policies")
    assert types == [("text",)]


def test_rows_remember_where_and_when_they_came_from(raw_dir, tmp_path):
    database = tmp_path / "claims.db"
    land_raw_files(raw_dir, database)
    stamps = rows(database, "SELECT DISTINCT _source_file, _loaded_at FROM policies")
    assert len(stamps) == 1  # one load, one stamp
    assert stamps[0][0] == "policies.csv"


def test_running_twice_replaces_instead_of_doubling(raw_dir, tmp_path):
    database = tmp_path / "claims.db"
    land_raw_files(raw_dir, database)
    land_raw_files(raw_dir, database)
    assert rows(database, "SELECT COUNT(*) FROM policies") == [(3,)]


def test_missing_export_gives_a_helpful_error(raw_dir, tmp_path):
    (raw_dir / "payments.csv").unlink()
    with pytest.raises(FileNotFoundError, match="data_generation"):
        land_raw_files(raw_dir, tmp_path / "claims.db")
