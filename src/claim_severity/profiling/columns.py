"""Column profile: one row of health numbers for every column of every landed table.

The profiler only looks at the data. It never reads the mess-maker's settings or the
answer key, just as a real analyst only has the database to go on.
"""

import sqlite3

import pandas as pd

# Words that people and systems type when they mean "we don't know".
# Compared after trimming and upper-casing, so "n/a " and "N/A" both count.
PLACEHOLDERS = ["N/A", "NA", "NULL", "NONE", "UNKNOWN", "?", "-", "TBD"]

PROFILE_COLUMNS = [
    "table",
    "column",
    "rows",
    "blanks",
    "blank_pct",
    "placeholders",
    "untrimmed",
    "distinct_values",
    "min_length",
    "max_length",
]


def quote_name(name: str) -> str:
    """Wrap a table or column name in double quotes so SQL reads it as a name, never as code."""
    return '"' + name.replace('"', '""') + '"'


def list_columns(connection: sqlite3.Connection, table: str) -> list[str]:
    """The table's data columns, read from the database itself (lineage columns skipped)."""
    info = connection.execute(f"PRAGMA table_info({quote_name(table)})").fetchall()
    return [row[1] for row in info if not row[1].startswith("_")]


def profile_column(connection: sqlite3.Connection, table: str, column: str) -> dict:
    """Count blanks, placeholders, stray spaces, distinct values and lengths in one column."""
    col = quote_name(column)
    marks = ", ".join("?" for _ in PLACEHOLDERS)  # one ? per placeholder word
    query = f"""
        SELECT
            COUNT(*)                                       AS rows,
            COALESCE(SUM({col} IS NULL), 0)                AS blanks,
            COALESCE(SUM(UPPER(TRIM({col})) IN ({marks})), 0) AS placeholders,
            COALESCE(SUM({col} <> TRIM({col})), 0)         AS untrimmed,
            COUNT(DISTINCT {col})                          AS distinct_values,
            MIN(LENGTH({col}))                             AS min_length,
            MAX(LENGTH({col}))                             AS max_length
        FROM {quote_name(table)}
    """
    cursor = connection.execute(query, PLACEHOLDERS)  # the words go in as ? values, safely
    names = [part[0] for part in cursor.description]  # the AS names from the query
    return {"table": table, "column": column, **dict(zip(names, cursor.fetchone(), strict=True))}


def profile_tables(connection: sqlite3.Connection, tables: list[str]) -> pd.DataFrame:
    """Profile every column of the given tables into one tidy table."""
    rows = [
        profile_column(connection, table, column)
        for table in tables
        for column in list_columns(connection, table)
    ]
    profile = pd.DataFrame(rows)
    profile["blank_pct"] = (100 * profile["blanks"] / profile["rows"]).round(2)
    return profile[PROFILE_COLUMNS]
