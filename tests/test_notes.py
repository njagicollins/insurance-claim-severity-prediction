"""Fire drills for adjuster notes: right notes at the right time, real signal, real messiness."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from claim_severity.config import load_settings
from claim_severity.data_generation.claimants import generate_claimants
from claim_severity.data_generation.claims import (
    add_claim_details,
    add_final_cost,
    add_settlement,
    assign_claims,
    take_snapshot,
)
from claim_severity.data_generation.financials import build_checkpoints
from claim_severity.data_generation.notes import generate_notes, snapshot_notes
from claim_severity.data_generation.policies import generate_policies


def build(seed=42):
    """Policies -> claims truth -> claimants + checkpoints -> notes (small and fast)."""
    settings = load_settings().data_generation
    gen = dataclasses.replace(settings, n_policies=1_000, n_claims=5_000)
    rng = np.random.default_rng(seed)
    policies = generate_policies(gen, rng)
    claims = add_claim_details(assign_claims(policies, gen, rng), rng)
    claims = add_settlement(add_final_cost(claims, policies, gen, rng), rng)
    claimants = generate_claimants(claims, rng)
    checkpoints = build_checkpoints(claims, rng)
    notes = generate_notes(claims, claimants, checkpoints, rng)
    return gen, claims, claimants, checkpoints, notes


@pytest.fixture(scope="module")
def world():
    gen, claims, claimants, checkpoints, notes = build()
    return {
        "gen": gen,
        "claims": claims,
        "claimants": claimants,
        "checkpoints": checkpoints,
        "notes": notes,
    }


def notes_of_type(world, note_type):
    """The notes of one type, each next to its claim's details."""
    notes = world["notes"]
    return notes[notes["note_type"] == note_type].merge(world["claims"], on="claim_id")


# ── Right notes, right time ───────────────────────────────────────
def test_note_ids_are_unique_and_in_date_order(world):
    notes = world["notes"]
    assert notes["note_id"].is_unique
    assert notes["note_id"].str.fullmatch(r"NTE-\d{7}").all()
    assert notes["note_date"].is_monotonic_increasing


def test_one_first_notice_per_claim_on_the_report_date(world):
    first = notes_of_type(world, "first_notice")
    assert first["claim_id"].is_unique
    assert len(first) == len(world["claims"])
    assert (first["note_date"] == first["report_date"]).all()


def test_one_review_note_per_review_checkpoint(world):
    progress = world["checkpoints"]["progress"]
    n_reviews = ((progress > 0) & (progress < 1)).sum()
    assert len(notes_of_type(world, "review")) == n_reviews


def test_one_closing_note_per_claim_on_the_close_date(world):
    closing = notes_of_type(world, "closing")
    assert closing["claim_id"].is_unique
    assert len(closing) == len(world["claims"])
    assert (closing["note_date"] == closing["close_date"]).all()


# ── Leakage is where we expect it, and only there ─────────────────
def test_closing_note_gives_away_the_final_cost(world):
    closing = notes_of_type(world, "closing")
    amounts = [f"${cost:,.0f}" for cost in closing["final_cost"]]
    texts = closing["note_text"]
    assert all(amount in text for amount, text in zip(amounts, texts, strict=True))


def test_first_notice_never_mentions_money_or_settlement(world):
    first_text = notes_of_type(world, "first_notice")["note_text"].str.lower()
    assert not first_text.str.contains("$", regex=False).any()
    assert not first_text.str.contains("settled").any()


# ── The text carries real signal (and real traps) ────────────────
def test_lawyers_show_up_in_the_first_notice(world):
    first = notes_of_type(world, "first_notice")
    with_lawyer = first[first["attorney_represented"]]
    mentions = with_lawyer["note_text"].str.lower().str.contains("atty|counsel")
    assert mentions.mean() > 0.8  # not 100%: a typo can hide the word


def test_negation_trap_exists(world):
    first = notes_of_type(world, "first_notice")
    uninjured_text = first.loc[~first["injury_involved"], "note_text"].str.lower()
    assert uninjured_text.str.contains("inj").any()  # "no inj at scene", "denies injury"


def test_claimant_names_appear_in_the_text(world):
    first = notes_of_type(world, "first_notice").merge(world["claimants"], on="claim_id")
    found = [
        name.lower() in text.lower()
        for name, text in zip(first["full_name"], first["note_text"], strict=True)
    ]
    assert np.mean(found) > 0.8  # personal data to mask later; typos hide a few


# ── Writing style ─────────────────────────────────────────────────
def test_caps_is_a_habit_of_the_adjuster(world):
    notes = world["notes"]
    in_caps = notes["note_text"] == notes["note_text"].str.upper()
    share_per_adjuster = in_caps.groupby(notes["adjuster_id"]).mean()
    assert share_per_adjuster.isin([0.0, 1.0]).all()  # always or never
    assert (share_per_adjuster == 1.0).any()


# ── Snapshot ──────────────────────────────────────────────────────
def test_snapshot_drops_notes_not_written_yet(world):
    seen = snapshot_notes(world["notes"], world["gen"])
    assert (seen["note_date"] <= pd.Timestamp(world["gen"].end_date)).all()

    claims = take_snapshot(world["claims"], world["gen"])
    open_ids = set(claims.loc[claims["status"] == "open", "claim_id"])
    closing_ids = set(seen.loc[seen["note_type"] == "closing", "claim_id"])
    assert not open_ids & closing_ids  # an open claim has no closing note yet


# ── Reproducible ──────────────────────────────────────────────────
def test_same_seed_gives_identical_notes():
    *_, first = build(seed=42)
    *_, second = build(seed=42)
    pd.testing.assert_frame_equal(first, second)
