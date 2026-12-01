"""Tests for the column profile: do the counts match a tiny table we can check by eye?"""

import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from claim_severity.profiling.columns import (
    PROFILE_COLUMNS,
    list_columns,
    profile_column,
    profile_tables,
    quote_name,
)

# A tiny landed table: every value is text, the way the landing step stores it.
STATES = pd.DataFrame(
    {
        "policy_id": ["POL-1", "POL-2", "POL-3", "POL-3", "POL-5"],
        "state": ["TX", " n/a", None, "?", "TX "],
        "_source_file": "policies.csv",  # lineage column: not part of the data
    }
)


@pytest.fixture
def connection():
    """A throwaway in-memory database holding the tiny table."""
    with closing(sqlite3.connect(":memory:")) as conn:
        STATES.to_sql("policies", conn, index=False)
        yield conn


def test_quote_name_keeps_a_strange_name_a_name():
    assert quote_name("state") == '"state"'
    assert quote_name('my "odd" col') == '"my ""odd"" col"'


def test_lineage_columns_are_not_profiled(connection):
    assert list_columns(connection, "policies") == ["policy_id", "state"]


def test_profile_counts_what_we_can_see(connection):
    state = profile_column(connection, "policies", "state")
    assert state["rows"] == 5
    assert state["blanks"] == 1  # the None
    assert state["placeholders"] == 2  # " n/a" and "?", whatever the case or spaces
    assert state["untrimmed"] == 2  # " n/a" and "TX "
    assert state["distinct_values"] == 4  # "TX", " n/a", "?", "TX " (blanks don't count)
    assert (state["min_length"], state["max_length"]) == (1, 4)


def test_repeated_ids_show_up_as_fewer_distinct_values(connection):
    ids = profile_column(connection, "policies", "policy_id")
    assert ids["rows"] - ids["distinct_values"] == 1  # POL-3 appears twice


def test_profile_tables_gives_one_row_per_column(connection):
    profile = profile_tables(connection, ["policies"])
    assert list(profile.columns) == PROFILE_COLUMNS
    assert list(profile["column"]) == ["policy_id", "state"]
    assert profile.loc[profile["column"] == "state", "blank_pct"].item() == 20.0


def test_an_empty_table_profiles_as_zeros(connection):
    STATES.head(0).to_sql("empty", connection, index=False)
    profile = profile_tables(connection, ["empty"])
    assert (profile[["rows", "blanks", "placeholders", "untrimmed"]] == 0).all().all()
