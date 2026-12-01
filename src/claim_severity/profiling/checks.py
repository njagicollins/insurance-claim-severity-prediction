"""Data quality checks: plain-English rules, each written as SQL that counts the rows breaking it.

A check that finds 0 rows passes. Every check reads the database only; nothing is fixed here.
"""

import sqlite3
from dataclasses import dataclass

import pandas as pd

from claim_severity.profiling.columns import list_columns, quote_name

# What a clean date looks like: 2023-05-01 (ISO). GLOB is SQLite's simple pattern match.
ISO_DATE = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]"

# Each table's ID column (what one row is about) and the parent each child row points to.
ID_COLUMNS = {
    "policies": "policy_id",
    "claims": "claim_id",
    "claimants": "claimant_id",
    "reserves": "reserve_id",
    "payments": "payment_id",
    "loss_history": "policy_id",
}
PARENTS = {
    "claims": ("policy_id", "policies"),
    "claimants": ("claim_id", "claims"),
    "reserves": ("claim_id", "claims"),
    "payments": ("claim_id", "claims"),
}
MONEY_COLUMNS = {
    "policies": ["annual_premium", "coverage_limit", "deductible"],
    "claims": ["final_cost"],
    "reserves": ["outstanding_reserve"],
    "payments": ["amount"],
    "loss_history": ["prior_incurred_3yr"],
}

CHECK_RESULT_COLUMNS = ["check", "table", "rule", "rows", "failing_rows", "failing_pct"]


@dataclass(frozen=True)
class Check:
    """One rule: a short name, the table it is about, the rule in words, the SQL that counts."""

    name: str
    table: str
    rule: str
    sql: str  # must return one number: how many rows break the rule


def as_number(column: str) -> str:
    """SQL that reads money text like "$1,200.00" or "USD 1200" as the number 1200."""
    stripped = f"REPLACE(REPLACE(REPLACE({quote_name(column)}, 'USD ', ''), '$', ''), ',', '')"
    return f"CAST({stripped} AS REAL)"


def duplicate_checks() -> list[Check]:
    """Exact copies of a whole row, and IDs that appear on more than one row."""
    checks = []
    for table, id_column in ID_COLUMNS.items():
        t, key = quote_name(table), quote_name(id_column)
        checks.append(
            Check(
                f"{table}.exact_duplicates",
                table,
                "no row is an exact copy of another",
                f"SELECT COUNT(*) - (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM {t})) FROM {t}",
            )
        )
        checks.append(
            Check(
                f"{table}.repeated_{id_column}",
                table,
                f"each {id_column} appears once",
                f"SELECT COUNT(*) - COUNT(DISTINCT {key}) FROM {t}",
            )
        )
    return checks


def orphan_checks() -> list[Check]:
    """Child rows that point to a parent that does not exist (they vanish in an inner join)."""
    checks = []
    for child, (key, parent) in PARENTS.items():
        c, p, k = quote_name(child), quote_name(parent), quote_name(key)
        checks.append(
            Check(
                f"{child}.orphan_{key}",
                child,
                f"every {key} exists in {parent}",
                f"SELECT COUNT(*) FROM {c} "
                f"WHERE {k} NOT IN (SELECT {k} FROM {p} WHERE {k} IS NOT NULL)",
            )
        )
    return checks


def format_checks(connection: sqlite3.Connection) -> list[Check]:
    """Dates not written as ISO, and money not written as a plain number."""
    checks = []
    for table in ID_COLUMNS:
        for column in list_columns(connection, table):
            col = quote_name(column)
            if column.endswith("_date"):
                checks.append(
                    Check(
                        f"{table}.{column}_not_iso",
                        table,
                        f"{column} is written YYYY-MM-DD",
                        f"SELECT COUNT(*) FROM {quote_name(table)} "
                        f"WHERE {col} IS NOT NULL AND {col} NOT GLOB '{ISO_DATE}'",
                    )
                )
            if column in MONEY_COLUMNS.get(table, []):
                checks.append(
                    Check(
                        f"{table}.{column}_not_plain",
                        table,
                        f"{column} is a plain number",
                        f"SELECT COUNT(*) FROM {quote_name(table)} "
                        f"WHERE {col} IS NOT NULL AND {col} GLOB '*[^0-9.-]*'",
                    )
                )
    return checks


# Business rules. Dates are compared only when both are ISO: other formats don't sort right.
RULE_CHECKS = [
    Check(
        "payments.negative_amount",
        "payments",
        "a payment is never below zero",
        f"SELECT COUNT(*) FROM payments WHERE {as_number('amount')} < 0",
    ),
    Check(
        "claimants.impossible_age",
        "claimants",
        "age_at_loss is between 14 and 100",
        "SELECT COUNT(*) FROM claimants WHERE CAST(age_at_loss AS INTEGER) NOT BETWEEN 14 AND 100",
    ),
    Check(
        "policies.impossible_employee_count",
        "policies",
        "employee_count is below 100,000",
        "SELECT COUNT(*) FROM policies WHERE CAST(employee_count AS INTEGER) >= 100000",
    ),
    Check(
        "claims.reported_before_loss",
        "claims",
        "report_date is on or after loss_date",
        f"SELECT COUNT(*) FROM claims WHERE loss_date GLOB '{ISO_DATE}' "
        f"AND report_date GLOB '{ISO_DATE}' AND report_date < loss_date",
    ),
    Check(
        "claims.closed_before_reported",
        "claims",
        "close_date is on or after report_date",
        f"SELECT COUNT(*) FROM claims WHERE close_date GLOB '{ISO_DATE}' "
        f"AND report_date GLOB '{ISO_DATE}' AND close_date < report_date",
    ),
]


def build_checks(connection: sqlite3.Connection) -> list[Check]:
    """Every check, in the order a reader meets them: duplicates, orphans, formats, rules."""
    return duplicate_checks() + orphan_checks() + format_checks(connection) + RULE_CHECKS


def run_checks(connection: sqlite3.Connection, checks: list[Check]) -> pd.DataFrame:
    """Run each check and report how many rows break its rule, out of how many."""
    results = []
    for check in checks:
        failing = connection.execute(check.sql).fetchone()[0]
        rows = connection.execute(f"SELECT COUNT(*) FROM {quote_name(check.table)}").fetchone()[0]
        results.append([check.name, check.table, check.rule, rows, failing])
    report = pd.DataFrame(results, columns=CHECK_RESULT_COLUMNS[:-1])
    report["failing_pct"] = (100 * report["failing_rows"] / report["rows"]).round(2)
    return report
