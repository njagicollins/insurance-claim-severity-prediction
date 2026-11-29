"""Fire drills for the loss history table: one row per policy, looks backwards, carries signal."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from claim_severity.config import load_settings
from claim_severity.data_generation.loss_history import generate_loss_history
from claim_severity.data_generation.policies import generate_policies


def build(seed=42):
    """Policies -> loss history (small and fast)."""
    settings = load_settings().data_generation
    gen = dataclasses.replace(settings, n_policies=2_000)
    rng = np.random.default_rng(seed)
    policies = generate_policies(gen, rng)
    return policies, generate_loss_history(policies, rng)


@pytest.fixture(scope="module")
def history_with_policy():
    """Each policy's loss history next to the policy's details."""
    policies, history = build()
    return history.merge(policies, on="policy_id", validate="one_to_one")


def test_one_row_per_policy(history_with_policy):
    assert len(history_with_policy) == 2_000


def test_history_is_known_on_the_policy_start_date(history_with_policy):
    assert (history_with_policy["as_of_date"] == history_with_policy["effective_date"]).all()


def test_counts_are_whole_numbers_and_never_negative(history_with_policy):
    counts = history_with_policy["prior_claim_count_3yr"]
    assert pd.api.types.is_integer_dtype(counts)
    assert (counts >= 0).all()


def test_no_claims_means_no_cost_and_claims_mean_some_cost(history_with_policy):
    no_claims = history_with_policy["prior_claim_count_3yr"] == 0
    assert (history_with_policy.loc[no_claims, "prior_incurred_3yr"] == 0).all()
    assert (history_with_policy.loc[~no_claims, "prior_incurred_3yr"] > 0).all()


def test_riskier_industries_had_more_past_claims(history_with_policy):
    mean_claims = history_with_policy.groupby("industry")["prior_claim_count_3yr"].mean()
    assert mean_claims["construction"] > mean_claims["professional_services"]


def test_same_seed_gives_identical_history():
    _, first = build(seed=42)
    _, second = build(seed=42)
    pd.testing.assert_frame_equal(first, second)
