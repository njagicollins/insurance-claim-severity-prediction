"""Fire drills for the mess-maker: damage lands where we say, and the answer key tells the truth."""

import dataclasses
from datetime import date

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
from claim_severity.data_generation.financials import (
    build_checkpoints,
    generate_payments,
    generate_reserves,
    snapshot_financials,
)
from claim_severity.data_generation.messiness import (
    ABBREVIATIONS,
    ANSWER_KEY_COLUMNS,
    CAUSE_CODE_MIGRATION,
    ID_COLUMNS,
    IMPOSSIBLE_AGES,
    NUMBER_PLACEHOLDER,
    TEXT_PLACEHOLDERS,
    add_code_migration,
    add_disguised_missing,
    add_duplicates,
    add_inconsistent_labels,
    add_informative_missing,
    add_invalid_values,
    add_mixed_formats,
    add_near_duplicates,
    add_orphans,
    add_random_missing,
    make_messy,
)
from claim_severity.data_generation.policies import generate_policies


def build(seed=42):
    """Policies -> claims snapshot, claimants and financials (small and fast)."""
    settings = load_settings().data_generation
    gen = dataclasses.replace(settings, n_policies=2_000, n_claims=10_000)
    rng = np.random.default_rng(seed)
    policies = generate_policies(gen, rng)
    claims = add_claim_details(assign_claims(policies, gen, rng), rng)
    claims = add_settlement(add_final_cost(claims, policies, gen, rng), rng)
    claimants = generate_claimants(claims, rng)
    checkpoints = build_checkpoints(claims, rng)
    reserves, payments = snapshot_financials(
        generate_reserves(checkpoints), generate_payments(checkpoints, claims, rng), gen
    )
    return policies, take_snapshot(claims, gen), claimants, reserves, payments


@pytest.fixture(scope="module")
def world():
    policies, claims, claimants, reserves, payments = build()
    return {
        "policies": policies,
        "claims": claims,
        "claimants": claimants,
        "reserves": reserves,
        "payments": payments,
    }


# ── Random missing ────────────────────────────────────────────────
def test_random_missing_blanks_about_the_right_share(world):
    dirty, key = add_random_missing(world["policies"], "policies", 0.05, np.random.default_rng(1))
    share = dirty["industry"].isna().mean()
    assert 0.04 < share < 0.06
    assert list(key.columns) == ANSWER_KEY_COLUMNS


def test_answer_key_points_at_exactly_the_blanked_cells(world):
    clean = world["policies"]
    dirty, key = add_random_missing(clean, "policies", 0.05, np.random.default_rng(1))
    for column in ["industry", "annual_premium"]:
        blanked = set(dirty.loc[dirty[column].isna(), "policy_id"])
        recorded = set(key.loc[key["column"] == column, "row_id"])
        assert blanked == recorded


def test_answer_key_remembers_the_original_value(world):
    clean = world["policies"]
    _, key = add_random_missing(clean, "policies", 0.05, np.random.default_rng(1))
    row = key[key["column"] == "industry"].iloc[0]
    original = clean.loc[clean["policy_id"] == row["row_id"], "industry"].iloc[0]
    assert row["original_value"] == str(original)


def test_damage_never_changes_the_input(world):
    clean = world["policies"]
    before = clean.copy()
    add_random_missing(clean, "policies", 0.5, np.random.default_rng(1))
    add_disguised_missing(clean, "policies", 0.5, np.random.default_rng(1))
    pd.testing.assert_frame_equal(clean, before)


def test_cells_that_are_already_blank_are_skipped():
    table = pd.DataFrame({"payment_id": ["P1", "P2", "P3"], "payment_type": [None, "legal", None]})
    _, key = add_random_missing(table, "payments", 1.0, np.random.default_rng(1))
    assert key["row_id"].tolist() == ["P2"]  # only the cell that had a value


def test_tables_without_targets_come_back_untouched():
    table = pd.DataFrame({"reserve_id": ["R1"], "outstanding_reserve": [500.0]})
    dirty, key = add_random_missing(table, "reserves", 1.0, np.random.default_rng(1))
    pd.testing.assert_frame_equal(dirty, table)
    assert key.empty
    assert list(key.columns) == ANSWER_KEY_COLUMNS


def test_same_seed_gives_the_same_damage(world):
    _, key_a = add_random_missing(world["claims"], "claims", 0.05, np.random.default_rng(3))
    _, key_b = add_random_missing(world["claims"], "claims", 0.05, np.random.default_rng(3))
    pd.testing.assert_frame_equal(key_a, key_b)


# ── Informative missing ───────────────────────────────────────────
def test_litigated_claims_lose_the_attorney_flag_more_often(world):
    dirty, _ = add_informative_missing(world["claims"], 0.03, np.random.default_rng(1))
    blank = dirty["attorney_represented"].isna()
    litigated = dirty["litigated"]
    assert blank[litigated].mean() > 3 * blank[~litigated].mean()


def test_informative_missing_is_recorded(world):
    dirty, key = add_informative_missing(world["claims"], 0.03, np.random.default_rng(1))
    assert len(key) == dirty["attorney_represented"].isna().sum()
    assert set(key["issue"]) == {"missing_informative"}


# ── Disguised missing ─────────────────────────────────────────────
def test_disguised_missing_hides_from_isna(world):
    clean = world["policies"]
    dirty, key = add_disguised_missing(clean, "policies", 0.05, np.random.default_rng(1))
    assert dirty["state"].isna().sum() == clean["state"].isna().sum()  # pandas sees nothing new
    assert len(key) > 0


def test_disguised_missing_uses_the_right_placeholders(world):
    dirty, key = add_disguised_missing(
        world["policies"], "policies", 0.05, np.random.default_rng(1)
    )
    states = key.loc[key["column"] == "state", "dirty_value"]
    assert set(states) <= set(TEXT_PLACEHOLDERS)
    fake_counts = (dirty["employee_count"] == NUMBER_PLACEHOLDER).sum()
    assert fake_counts == (key["column"] == "employee_count").sum()


# ── Duplicates ────────────────────────────────────────────────────
def test_exact_duplicates_are_true_copies(world):
    clean = world["policies"]
    dirty, key = add_duplicates(clean, "policies", 0.02, np.random.default_rng(1))
    assert len(dirty) == len(clean) + len(key)
    assert len(dirty.drop_duplicates()) == len(clean)  # removing copies gives the clean table back
    assert set(key["issue"]) == {"duplicate"}


def test_near_duplicates_get_new_ids_that_point_back_to_the_original(world):
    clean = world["policies"]
    dirty, key = add_near_duplicates(clean, "policies", 0.02, np.random.default_rng(1))
    assert dirty["policy_id"].is_unique  # new IDs never clash with old ones
    assert not key["row_id"].isin(clean["policy_id"]).any()
    assert key["original_value"].isin(clean["policy_id"]).all()


def test_near_duplicates_survive_drop_duplicates(world):
    clean = world["policies"]
    dirty, key = add_near_duplicates(clean, "policies", 0.02, np.random.default_rng(1))
    assert len(dirty.drop_duplicates()) == len(clean) + len(key)  # the easy fix misses them


def test_near_duplicate_names_differ_only_slightly(world):
    clean = world["policies"].set_index("policy_id")
    dirty, key = add_near_duplicates(world["policies"], "policies", 0.02, np.random.default_rng(1))
    original = clean.loc[key["original_value"], "insured_name"].to_numpy()
    copy = dirty.set_index("policy_id").loc[key["row_id"], "insured_name"].to_numpy()
    assert (original != copy).all()
    squash = np.vectorize(lambda name: " ".join(name.upper().rstrip(".").split()))
    assert (squash(original) == squash(copy)).all()  # same name once tidied


def test_tables_without_near_duplicates_come_back_untouched(world):
    dirty, key = add_near_duplicates(world["claims"], "claims", 0.5, np.random.default_rng(1))
    assert dirty is world["claims"]
    assert key.empty


# ── Inconsistent labels ───────────────────────────────────────────
def test_every_messy_label_still_means_a_real_category(world):
    clean = world["policies"]
    dirty, key = add_inconsistent_labels(clean, "policies", 0.05, np.random.default_rng(1))
    labels = key[key["column"] == "product_line"]
    unabbreviate = {short: long for long, short in ABBREVIATIONS.items()}
    tidy = labels["dirty_value"].str.strip().replace(unabbreviate)
    tidy = tidy.str.lower().str.replace(" ", "_")
    assert (tidy == labels["original_value"]).all()  # tidying gives the original back
    assert dirty["product_line"].nunique() > clean["product_line"].nunique()


def test_labels_change_only_the_recorded_cells(world):
    clean = world["policies"]
    dirty, key = add_inconsistent_labels(clean, "policies", 0.05, np.random.default_rng(1))
    changed = clean.loc[clean["industry"] != dirty["industry"], "policy_id"]
    assert set(changed) == set(key.loc[key["column"] == "industry", "row_id"])


# ── Mixed formats ─────────────────────────────────────────────────
def test_mixed_dates_are_text_that_still_means_the_same_day(world):
    dirty, key = add_mixed_formats(world["claims"], "claims", 0.05, np.random.default_rng(1))
    dates = key[key["column"] == "loss_date"]
    parsed = pd.to_datetime(dates["dirty_value"], format="mixed")
    assert (parsed == pd.to_datetime(dates["original_value"])).all()
    other_style = ~dirty["loss_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    assert other_style.sum() == len(dates)  # only the damaged cells are in another style


def test_untouched_dates_in_a_mixed_column_stay_iso(world):
    dirty, key = add_mixed_formats(world["claims"], "claims", 0.05, np.random.default_rng(1))
    untouched = dirty.loc[~dirty["claim_id"].isin(key["row_id"]), "loss_date"]
    assert untouched.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()  # e.g. 2023-05-01, no time part


def test_mixed_money_still_means_the_same_amount(world):
    dirty, key = add_mixed_formats(world["policies"], "policies", 0.05, np.random.default_rng(1))
    money = key[key["column"] == "annual_premium"]
    numbers = money["dirty_value"].str.replace(r"[$,]|USD ", "", regex=True).astype(float)
    assert np.allclose(numbers, money["original_value"].astype(float), atol=0.5)  # USD drops cents


def test_zero_rate_keeps_the_column_type(world):
    dirty, key = add_mixed_formats(world["claims"], "claims", 0.0, np.random.default_rng(1))
    assert dirty["loss_date"].dtype == world["claims"]["loss_date"].dtype
    assert key.empty


# ── Code migration ────────────────────────────────────────────────
def test_codes_change_only_from_the_migration_date(world):
    clean = world["claims"]
    dirty, key = add_code_migration(clean, date(2023, 1, 1))
    before = clean["report_date"] < pd.Timestamp("2023-01-01")
    assert dirty.loc[before, "cause_of_loss"].equals(clean.loc[before, "cause_of_loss"])
    after = dirty.loc[~before, "cause_of_loss"].dropna()
    assert after.isin(CAUSE_CODE_MIGRATION.values()).all()
    assert len(key) == len(after)


def test_storm_and_weather_merge_into_one_code(world):
    _, key = add_code_migration(world["claims"], date(2023, 1, 1))
    merged = key[key["dirty_value"] == "WEATHER"]
    assert set(merged["original_value"]) == {"storm", "weather"}  # two old codes, one new


# ── Impossible values ─────────────────────────────────────────────
def test_payments_turn_negative(world):
    clean = world["payments"]
    dirty, key = add_invalid_values(clean, "payments", 0.01, np.random.default_rng(1))
    assert (dirty["amount"] < 0).sum() == len(key) > 0
    assert dirty["amount"].dtype == clean["amount"].dtype  # still numbers: nothing looks odd


def test_ages_become_impossible(world):
    dirty, key = add_invalid_values(world["claimants"], "claimants", 0.01, np.random.default_rng(1))
    assert dirty["age_at_loss"].isin(IMPOSSIBLE_AGES).sum() == len(key) > 0


def test_some_claims_close_before_they_were_reported(world):
    clean = world["claims"]
    dirty, key = add_invalid_values(clean, "claims", 0.01, np.random.default_rng(1))
    assert (clean["close_date"] < clean["report_date"]).sum() == 0  # the truth is sane
    assert (dirty["close_date"] < dirty["report_date"]).sum() == len(key) > 0


# ── Orphans ───────────────────────────────────────────────────────
def test_orphans_point_at_claims_that_do_not_exist(world):
    claims = world["claims"]
    dirty, key = add_orphans(world["payments"], "payments", claims, 0.01, np.random.default_rng(1))
    orphans = dirty.loc[~dirty["claim_id"].isin(claims["claim_id"]), "payment_id"]
    assert set(orphans) == set(key["row_id"])
    assert key["original_value"].isin(claims["claim_id"]).all()  # the real link is remembered


# ── Run everything ────────────────────────────────────────────────
@pytest.fixture(scope="module")
def messy(world):
    tables = {**world, "notes": pd.DataFrame({"note_id": ["NTE-1"], "note_text": ["IV insd"]})}
    before = {name: table.copy() for name, table in tables.items()}
    dirty, key = make_messy(tables, load_settings().messiness, np.random.default_rng(7))
    return {"tables": tables, "before": before, "dirty": dirty, "key": key}


def test_make_messy_adds_every_kind_of_damage(messy):
    expected = {
        "code_migration",
        "missing",
        "missing_informative",
        "disguised_missing",
        "inconsistent_label",
        "mixed_format",
        "invalid_value",
        "orphan",
        "duplicate",
        "near_duplicate",
    }
    assert set(messy["key"]["issue"]) == expected


def test_every_answer_key_row_points_at_a_real_row(messy):
    key, dirty = messy["key"], messy["dirty"]
    for name, id_column in ID_COLUMNS.items():
        if name in dirty:
            row_ids = key.loc[key["table"] == name, "row_id"]
            assert row_ids.isin(dirty[name][id_column]).all(), name


def test_make_messy_leaves_notes_and_inputs_alone(messy):
    assert messy["dirty"]["notes"] is messy["tables"]["notes"]
    for name, table in messy["tables"].items():
        pd.testing.assert_frame_equal(table, messy["before"][name])


def test_make_messy_is_reproducible(messy):
    _, again = make_messy(messy["tables"], load_settings().messiness, np.random.default_rng(7))
    pd.testing.assert_frame_equal(again, messy["key"])


def test_switched_off_messiness_changes_nothing(world):
    mess = dataclasses.replace(load_settings().messiness, enabled=False)
    dirty, key = make_messy(world, mess, np.random.default_rng(7))
    assert all(dirty[name] is world[name] for name in world)
    assert key.empty
