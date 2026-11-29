"""Fire drills for reserves and payments: the money adds up, and the snapshot hides the future."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from claim_severity.config import load_settings
from claim_severity.data_generation.claims import (
    add_claim_details,
    add_final_cost,
    add_settlement,
    assign_claims,
    take_snapshot,
)
from claim_severity.data_generation.financials import (
    MAX_REVIEWS,
    build_checkpoints,
    generate_payments,
    generate_reserves,
    snapshot_financials,
)
from claim_severity.data_generation.policies import generate_policies


def build(seed=42):
    """Policies -> claims truth -> checkpoints -> reserves + payments (small and fast)."""
    settings = load_settings().data_generation
    gen = dataclasses.replace(settings, n_policies=1_000, n_claims=5_000)
    rng = np.random.default_rng(seed)
    policies = generate_policies(gen, rng)
    claims = add_claim_details(assign_claims(policies, gen, rng), rng)
    claims = add_settlement(add_final_cost(claims, policies, gen, rng), rng)
    checkpoints = build_checkpoints(claims, rng)
    reserves = generate_reserves(checkpoints)
    payments = generate_payments(checkpoints, claims, rng)
    return gen, claims, checkpoints, reserves, payments


@pytest.fixture(scope="module")
def world():
    gen, claims, checkpoints, reserves, payments = build()
    return {
        "gen": gen,
        "claims": claims,
        "checkpoints": checkpoints,
        "reserves": reserves,
        "payments": payments,
    }


# ── Checkpoints ───────────────────────────────────────────────────
def test_each_claim_has_report_reviews_and_close(world):
    claims, checkpoints = world["claims"], world["checkpoints"]
    per_claim = checkpoints.groupby("claim_id")["event_date"].agg(["size", "min", "max"])
    per_claim = per_claim.join(claims.set_index("claim_id")[["report_date", "close_date"]])
    assert per_claim["size"].between(2, MAX_REVIEWS + 2).all()
    assert (per_claim["min"] == per_claim["report_date"]).all()
    assert (per_claim["max"] == per_claim["close_date"]).all()


def test_estimates_get_more_accurate_over_time(world):
    checkpoints = world["checkpoints"]
    true_cost = checkpoints["claim_id"].map(world["claims"].set_index("claim_id")["final_cost"])
    error = np.abs(np.log(checkpoints["estimate"] / true_cost))
    first_guess = error[checkpoints["progress"] == 0].median()
    late_guess = error[checkpoints["progress"].between(0.5, 0.99)].median()
    assert late_guess < first_guess


# ── Reserves ──────────────────────────────────────────────────────
def test_reserves_are_round_and_never_negative(world):
    reserve = world["reserves"]["outstanding_reserve"]
    assert (reserve >= 0).all()
    assert (reserve % 500 == 0).all()  # adjusters use round numbers


def test_reserve_drops_to_zero_at_close(world):
    last_reserve = world["reserves"].groupby("claim_id")["outstanding_reserve"].last()
    assert (last_reserve == 0).all()


# ── Payments ──────────────────────────────────────────────────────
def test_payments_add_up_to_the_final_cost(world):
    claims = world["claims"].set_index("claim_id")
    total_paid = world["payments"].groupby("claim_id")["amount"].sum()
    assert (world["payments"]["amount"] > 0).all()
    np.testing.assert_allclose(total_paid.reindex(claims.index), claims["final_cost"], atol=0.01)


def test_payments_happen_between_report_and_close(world):
    paid = world["payments"].merge(world["claims"], on="claim_id")
    assert (paid["payment_date"] > paid["report_date"]).all()
    assert (paid["payment_date"] <= paid["close_date"]).all()


def test_medical_payments_only_when_someone_was_hurt(world):
    paid = world["payments"].merge(world["claims"], on="claim_id")
    is_medical = paid["payment_type"] == "medical"
    assert paid.loc[is_medical, "injury_involved"].all()


# ── Snapshot ──────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def seen(world):
    """Claims, reserves and payments as the system showed them on the snapshot date."""
    claims = take_snapshot(world["claims"], world["gen"])
    reserves, payments = snapshot_financials(world["reserves"], world["payments"], world["gen"])
    return claims, reserves, payments


def test_snapshot_hides_future_money(seen, world):
    _, reserves, payments = seen
    snapshot = pd.Timestamp(world["gen"].end_date)
    assert (reserves["reserve_date"] <= snapshot).all()
    assert (payments["payment_date"] <= snapshot).all()


def test_no_money_rows_for_claims_not_reported_yet(seen):
    claims, reserves, payments = seen
    assert set(reserves["claim_id"]) <= set(claims["claim_id"])
    assert set(payments["claim_id"]) <= set(claims["claim_id"])


def test_closed_claims_are_fully_paid_and_open_ones_still_have_a_reserve(seen):
    claims, reserves, payments = seen
    paid = payments.groupby("claim_id")["amount"].sum()
    latest_reserve = reserves.groupby("claim_id")["outstanding_reserve"].last()
    closed = claims[claims["status"] == "closed"].set_index("claim_id")
    np.testing.assert_allclose(paid.reindex(closed.index), closed["final_cost"], atol=0.01)
    assert (latest_reserve.reindex(closed.index) == 0).all()

    open_ids = claims.loc[claims["status"] == "open", "claim_id"]
    incurred = paid.reindex(open_ids, fill_value=0) + latest_reserve.reindex(open_ids)
    assert (incurred > 0).all()  # paid so far + reserve left = best estimate of the total


# ── Reproducible ──────────────────────────────────────────────────
def test_same_seed_gives_identical_money_tables():
    *_, reserves_1, payments_1 = build(seed=42)
    *_, reserves_2, payments_2 = build(seed=42)
    pd.testing.assert_frame_equal(reserves_1, reserves_2)
    pd.testing.assert_frame_equal(payments_1, payments_2)
