"""Tests for the data quality checks: each rule counts exactly the rows we broke on purpose."""

import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from claim_severity.profiling.checks import (
    CHECK_RESULT_COLUMNS,
    RULE_CHECKS,
    as_number,
    duplicate_checks,
    format_checks,
    orphan_checks,
    run_checks,
)

# A tiny landed world. Each table hides one or two known problems.
POLICIES = pd.DataFrame({"policy_id": ["POL-1", "POL-2"], "employee_count": ["40", "999999"]})
CLAIMS = pd.DataFrame(
    {
        "claim_id": ["CLM-1", "CLM-2", "CLM-2"],  # CLM-2 is an exact copy
        "policy_id": ["POL-1", "POL-2", "POL-2"],
        "loss_date": ["2023-01-01", "01/05/2023", "01/05/2023"],  # US-style date, not ISO
        "report_date": ["2023-01-10", "2023-01-06", "2023-01-06"],
        "close_date": ["2023-01-05", None, None],  # CLM-1 closed before it was reported
    }
)
PAYMENTS = pd.DataFrame(
    {
        "payment_id": ["PAY-1", "PAY-2", "PAY-3", "PAY-4"],
        "claim_id": ["CLM-1", "CLM-9", None, "CLM-2"],  # CLM-9 does not exist
        "amount": ["100.00", "$-50.00", "USD 300", "1,250.50"],
    }
)


@pytest.fixture
def connection():
    """A throwaway in-memory database holding the tiny world."""
    with closing(sqlite3.connect(":memory:")) as conn:
        for name, table in [("policies", POLICIES), ("claims", CLAIMS), ("payments", PAYMENTS)]:
            table.to_sql(name, conn, index=False)
        yield conn


def failing(connection, checks, name):
    """How many rows break the check with this name."""
    report = run_checks(connection, [check for check in checks if check.name == name])
    return report["failing_rows"].item()


def test_money_text_is_read_as_a_number(connection):
    amounts = connection.execute(f"SELECT {as_number('amount')} FROM payments").fetchall()
    assert [value for (value,) in amounts] == [100.0, -50.0, 300.0, 1250.5]


def test_duplicates_are_counted_as_extra_copies(connection):
    checks = duplicate_checks()
    assert failing(connection, checks, "claims.exact_duplicates") == 1
    assert failing(connection, checks, "claims.repeated_claim_id") == 1
    assert failing(connection, checks, "payments.exact_duplicates") == 0


def test_orphans_point_to_a_missing_parent_and_blanks_are_not_orphans(connection):
    checks = orphan_checks()
    assert failing(connection, checks, "payments.orphan_claim_id") == 1  # only CLM-9
    assert failing(connection, checks, "claims.orphan_policy_id") == 0


def test_formats_flag_non_iso_dates_and_money_with_symbols(connection):
    checks = format_checks(connection)
    assert failing(connection, checks, "claims.loss_date_not_iso") == 2
    assert failing(connection, checks, "claims.close_date_not_iso") == 0  # blanks are fine
    assert failing(connection, checks, "payments.amount_not_plain") == 3


def test_business_rules_catch_impossible_values(connection):
    assert failing(connection, RULE_CHECKS, "payments.negative_amount") == 1
    assert failing(connection, RULE_CHECKS, "policies.impossible_employee_count") == 1
    assert failing(connection, RULE_CHECKS, "claims.closed_before_reported") == 1
    assert failing(connection, RULE_CHECKS, "claims.reported_before_loss") == 0


def test_report_has_one_row_per_check_with_a_share(connection):
    report = run_checks(connection, orphan_checks()[-1:])  # payments.orphan_claim_id
    assert list(report.columns) == CHECK_RESULT_COLUMNS
    assert report["failing_pct"].item() == 25.0  # 1 of 4 payments
