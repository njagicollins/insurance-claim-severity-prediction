"""Fire drills for the claims table: valid links, the hidden recipe, and the snapshot."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from claim_severity.config import load_settings
from claim_severity.data_generation.claims import (
    ADJUSTER_TEAM_SIZE,
    CAUSES_OF_LOSS,
    MAX_DAYS_TO_CLOSE,
    MAX_REPORT_LAG_DAYS,
    add_claim_details,
    add_final_cost,
    add_settlement,
    assign_claims,
    take_snapshot,
)
from claim_severity.data_generation.policies import generate_policies

N_POLICIES, N_CLAIMS = 1_000, 5_000  # small and fast, big enough for patterns to show


# ── Helpers ───────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def gen():
    settings = load_settings().data_generation
    return dataclasses.replace(settings, n_policies=N_POLICIES, n_claims=N_CLAIMS)


def build_truth(gen, seed=42):
    """Run every step in order, exactly as the real pipeline will."""
    rng = np.random.default_rng(seed)
    policies = generate_policies(gen, rng)
    claims = assign_claims(policies, gen, rng)
    claims = add_claim_details(claims, rng)
    claims = add_final_cost(claims, policies, gen, rng)
    claims = add_settlement(claims, rng)
    return policies, claims


@pytest.fixture(scope="module")
def world(gen):
    return build_truth(gen)


@pytest.fixture(scope="module")
def policies(world):
    return world[0]


@pytest.fixture(scope="module")
def truth(world):
    return world[1]


@pytest.fixture(scope="module")
def snapshot(truth, gen):
    return take_snapshot(truth, gen)


@pytest.fixture(scope="module")
def with_policy(truth, policies):
    """Each claim next to its policy's details."""
    return truth.merge(policies, on="policy_id", suffixes=("", "_policy"))


# ── Who and when ──────────────────────────────────────────────────
def test_claim_ids_are_unique_and_in_report_order(truth):
    assert len(truth) == N_CLAIMS
    assert truth["claim_id"].is_unique
    assert truth["claim_id"].str.fullmatch(r"CLM-\d{7}").all()
    assert truth["report_date"].is_monotonic_increasing


def test_every_claim_belongs_to_a_real_policy_of_the_same_line(with_policy):
    assert len(with_policy) == N_CLAIMS  # no claim lost in the merge = no orphans
    assert (with_policy["product_line"] == with_policy["product_line_policy"]).all()


def test_loss_happens_while_the_policy_is_active(with_policy, gen):
    loss = with_policy["loss_date"]
    assert (loss >= with_policy["effective_date"]).all()
    assert (loss < with_policy["expiry_date"]).all()
    assert loss.between(pd.Timestamp(gen.start_date), pd.Timestamp(gen.end_date)).all()


def test_report_comes_after_the_loss_but_not_too_late(truth):
    lag_days = (truth["report_date"] - truth["loss_date"]).dt.days
    assert lag_days.between(0, MAX_REPORT_LAG_DAYS).all()


# ── What happened ─────────────────────────────────────────────────
def test_causes_belong_to_their_product_line(truth):
    for line, causes in CAUSES_OF_LOSS.items():
        line_causes = truth.loc[truth["product_line"] == line, "cause_of_loss"]
        assert set(line_causes) <= set(causes)


def test_injury_follows_the_type_of_cover(truth):
    workers_comp = truth["product_line"] == "workers_compensation"
    property_theft = (truth["product_line"] == "commercial_property") & (
        truth["cause_of_loss"] == "theft"
    )
    assert truth.loc[workers_comp, "injury_involved"].all()
    assert not truth.loc[property_theft, "injury_involved"].any()


def test_each_adjuster_works_for_one_product_line(truth):
    lines_per_adjuster = truth.groupby("adjuster_id")["product_line"].nunique()
    assert (lines_per_adjuster == 1).all()
    assert truth["adjuster_id"].nunique() <= sum(ADJUSTER_TEAM_SIZE.values())


# ── How much (the hidden cost recipe) ─────────────────────────────
def test_cost_is_positive_and_within_the_coverage_limit(with_policy):
    assert (with_policy["final_cost"] > 0).all()
    assert (with_policy["final_cost"] <= with_policy["coverage_limit"]).all()


@pytest.mark.parametrize("driver", ["injury_involved", "attorney_represented"])
def test_cost_drivers_push_cost_up(truth, driver):
    median_cost = truth.groupby(driver)["final_cost"].median()
    assert median_cost[True] > median_cost[False]


def test_inflation_makes_later_claims_dearer(truth):
    median_by_year = truth.groupby(truth["loss_date"].dt.year)["final_cost"].median()
    assert median_by_year[2025] > median_by_year[2020]


def test_high_severity_is_rare(truth):
    high_share = (truth["final_cost"] >= 100_000).mean()
    assert 0.02 < high_share < 0.15


# ── How long ──────────────────────────────────────────────────────
def test_close_date_is_report_date_plus_duration(truth):
    assert truth["days_to_close"].between(1, MAX_DAYS_TO_CLOSE).all()
    expected = truth["report_date"] + pd.to_timedelta(truth["days_to_close"], unit="D")
    assert (truth["close_date"] == expected).all()


def test_court_cases_mostly_start_with_a_lawyer_and_take_longer(truth):
    court_rate = truth.groupby("attorney_represented")["litigated"].mean()
    assert court_rate[True] > court_rate[False]
    median_days = truth.groupby("litigated")["days_to_close"].median()
    assert median_days[True] > median_days[False]


# ── The snapshot ──────────────────────────────────────────────────
def test_snapshot_leaves_out_claims_not_reported_yet(snapshot, gen):
    assert (snapshot["report_date"] <= pd.Timestamp(gen.end_date)).all()


def test_open_claims_have_no_future_and_closed_claims_do(snapshot, gen):
    is_open = snapshot["status"] == "open"
    future = ["final_cost", "close_date", "days_to_close"]
    assert set(snapshot["status"]) == {"open", "closed"}
    assert snapshot.loc[is_open, future].isna().all().all()
    assert snapshot.loc[~is_open, future].notna().all().all()
    assert (snapshot.loc[~is_open, "close_date"] <= pd.Timestamp(gen.end_date)).all()


def test_snapshot_keeps_days_as_whole_numbers(snapshot):
    assert snapshot["days_to_close"].dtype == "Int64"


def test_snapshot_does_not_change_the_truth(truth):
    assert truth["final_cost"].notna().all()
    assert "status" not in truth.columns


# ── Reproducible ──────────────────────────────────────────────────
def test_same_seed_gives_identical_claims(gen, truth):
    _, again = build_truth(gen, seed=42)
    pd.testing.assert_frame_equal(truth, again)
