"""Fire drills for the claimants table: one per claim, consistent with the claim, repeatable."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from claim_severity.config import load_settings
from claim_severity.data_generation.claimants import (
    CLAIMANT_BY_CAUSE,
    CLAIMANT_TYPES,
    INJURY_TYPES,
    SERIOUS_CLAIM_COST,
    generate_claimants,
)
from claim_severity.data_generation.claims import (
    add_claim_details,
    add_final_cost,
    add_settlement,
    assign_claims,
)
from claim_severity.data_generation.policies import generate_policies


def build(seed=42):
    """Policies -> claims truth -> claimants, in pipeline order (small and fast)."""
    settings = load_settings().data_generation
    gen = dataclasses.replace(settings, n_policies=1_000, n_claims=5_000)
    rng = np.random.default_rng(seed)
    policies = generate_policies(gen, rng)
    claims = add_claim_details(assign_claims(policies, gen, rng), rng)
    claims = add_settlement(add_final_cost(claims, policies, gen, rng), rng)
    return claims, generate_claimants(claims, rng)


@pytest.fixture(scope="module")
def claimants_with_claim():
    """Each claimant next to its claim's details."""
    claims, claimants = build()
    return claimants.merge(claims, on="claim_id", validate="one_to_one")


# ── One claimant per claim ────────────────────────────────────────
def test_one_claimant_per_claim_with_well_formed_ids(claimants_with_claim):
    assert len(claimants_with_claim) == 5_000
    assert claimants_with_claim["claimant_id"].is_unique
    assert claimants_with_claim["claimant_id"].str.fullmatch(r"CLT-\d{7}").all()


# ── Consistent with the claim ─────────────────────────────────────
def test_claimant_type_fits_the_product_line(claimants_with_claim):
    overridden = claimants_with_claim["cause_of_loss"].isin(CLAIMANT_BY_CAUSE)
    for line, types in CLAIMANT_TYPES.items():
        rows = (claimants_with_claim["product_line"] == line) & ~overridden
        assert set(claimants_with_claim.loc[rows, "claimant_type"]) <= set(types)


@pytest.mark.parametrize(("cause", "who"), list(CLAIMANT_BY_CAUSE.items()))
def test_some_causes_decide_the_claimant(claimants_with_claim, cause, who):
    rows = claimants_with_claim["cause_of_loss"] == cause
    assert (claimants_with_claim.loc[rows, "claimant_type"] == who).all()


def test_only_people_have_an_age(claimants_with_claim):
    is_business = claimants_with_claim["claimant_type"] == "insured_business"
    assert claimants_with_claim.loc[is_business, "age_at_loss"].isna().all()
    assert claimants_with_claim.loc[~is_business, "age_at_loss"].between(16, 85).all()


def test_injury_type_only_when_someone_was_hurt(claimants_with_claim):
    has_type = claimants_with_claim["injury_type"].notna()
    assert (has_type == claimants_with_claim["injury_involved"]).all()
    assert set(claimants_with_claim.loc[has_type, "injury_type"]) <= set(INJURY_TYPES)


def test_serious_claims_have_more_head_injuries(claimants_with_claim):
    injured = claimants_with_claim[claimants_with_claim["injury_involved"]]
    is_serious = injured["final_cost"] >= SERIOUS_CLAIM_COST
    head_share = (injured["injury_type"] == "head").groupby(is_serious).mean()
    assert head_share[True] > head_share[False]


def test_names_and_phone_numbers_are_filled_in(claimants_with_claim):
    for column in ["full_name", "phone_number"]:
        assert (claimants_with_claim[column].str.len() > 0).all()


# ── Reproducible ──────────────────────────────────────────────────
def test_same_seed_gives_identical_claimants():
    _, first = build(seed=42)
    _, second = build(seed=42)
    pd.testing.assert_frame_equal(first, second)
