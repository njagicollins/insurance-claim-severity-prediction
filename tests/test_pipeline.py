"""Fire drills for the one-command pipeline: every table built, nothing leaks, files saved."""

import dataclasses

import pandas as pd
import pytest

from claim_severity.config import load_settings
from claim_severity.data_generation.pipeline import generate_dataset, write_dataset

TABLES = {"policies", "claims", "claimants", "reserves", "payments", "loss_history", "notes"}


@pytest.fixture(scope="module")
def small_settings(tmp_path_factory):
    """Real settings, but a small world written to a throwaway folder."""
    settings = load_settings()
    out = tmp_path_factory.mktemp("data")
    return dataclasses.replace(
        settings,
        paths=dataclasses.replace(
            settings.paths, raw_data=out / "raw", answer_key=out / "answer_key"
        ),
        data_generation=dataclasses.replace(
            settings.data_generation, n_policies=500, n_claims=2_000
        ),
    )


@pytest.fixture(scope="module")
def dataset(small_settings):
    return generate_dataset(small_settings)


def test_every_table_is_built(dataset):
    clean, dirty, _ = dataset
    assert set(clean) == set(dirty) == TABLES


def test_claimants_exist_only_for_claims_in_the_snapshot(dataset):
    clean, _, _ = dataset
    assert clean["claimants"]["claim_id"].isin(clean["claims"]["claim_id"]).all()
    assert clean["claimants"]["claim_id"].is_unique


def test_clean_tables_have_no_orphans(dataset):
    clean, _, _ = dataset
    for name in ["reserves", "payments", "notes"]:
        assert clean[name]["claim_id"].isin(clean["claims"]["claim_id"]).all(), name


def test_same_seed_gives_the_same_dataset(small_settings, dataset):
    _, _, key = dataset
    _, _, again = generate_dataset(small_settings)
    pd.testing.assert_frame_equal(again, key)


def test_changing_the_mess_does_not_change_the_world(small_settings, dataset):
    clean, _, _ = dataset
    messier = dataclasses.replace(
        small_settings,
        messiness=dataclasses.replace(small_settings.messiness, missing_rate=0.2),
    )
    clean_again, _, _ = generate_dataset(messier)
    for name in TABLES:
        pd.testing.assert_frame_equal(clean_again[name], clean[name])


def test_switched_off_mess_gives_clean_raw_data(small_settings):
    tidy = dataclasses.replace(
        small_settings,
        messiness=dataclasses.replace(small_settings.messiness, enabled=False),
    )
    clean, dirty, key = generate_dataset(tidy)
    assert all(dirty[name] is clean[name] for name in TABLES)
    assert key.empty


def test_write_dataset_saves_every_file(small_settings, dataset):
    clean, dirty, key = dataset
    paths = small_settings.paths
    write_dataset(clean, dirty, key, paths)
    for name in TABLES:
        assert (paths.raw_data / f"{name}.csv").is_file()
        assert (paths.answer_key / "clean" / f"{name}.csv").is_file()
    raw_claims = pd.read_csv(paths.raw_data / "claims.csv")
    assert len(raw_claims) == len(dirty["claims"])
    assert len(pd.read_csv(paths.answer_key / "changes.csv")) == len(key)
