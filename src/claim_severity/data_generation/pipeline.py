"""Build the whole synthetic dataset in one go: clean world -> snapshot -> mess -> CSV files.

Run it from the project root with:

    python -m claim_severity.data_generation

Outputs:
    data/raw/                     the messy tables, like exports from the insurer's systems
    data/answer_key/changes.csv   every change the mess-maker made
    data/answer_key/clean/        the same tables before the mess (to grade cleaning against)
"""

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from claim_severity.config import Paths, Settings, load_settings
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
from claim_severity.data_generation.loss_history import generate_loss_history
from claim_severity.data_generation.messiness import make_messy
from claim_severity.data_generation.notes import generate_notes, snapshot_notes
from claim_severity.data_generation.policies import generate_policies
from claim_severity.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def build_snapshot(settings: Settings, rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    """The clean world as the insurer sees it on end_date: one table per source file."""
    gen = settings.data_generation

    # 1. The full truth, including what happens after the snapshot date.
    policies = generate_policies(gen, rng)
    claims = assign_claims(policies, gen, rng)
    claims = add_claim_details(claims, rng)
    claims = add_final_cost(claims, policies, gen, rng)
    claims = add_settlement(claims, rng)
    claimants = generate_claimants(claims, rng)
    checkpoints = build_checkpoints(claims, rng)
    reserves = generate_reserves(checkpoints)
    payments = generate_payments(checkpoints, claims, rng)
    loss_history = generate_loss_history(policies, rng)
    notes = generate_notes(claims, claimants, checkpoints, rng)

    # 2. Cut it at the snapshot date: nothing from the future may leak out.
    snapshot_claims = take_snapshot(claims, gen)
    reserves, payments = snapshot_financials(reserves, payments, gen)
    known = claimants["claim_id"].isin(snapshot_claims["claim_id"])  # unreported claims: unknown
    tables = {
        "policies": policies,
        "claims": snapshot_claims,
        "claimants": claimants[known].reset_index(drop=True),
        "reserves": reserves,
        "payments": payments,
        "loss_history": loss_history,
        "notes": snapshot_notes(notes, gen),
    }
    for name, table in tables.items():
        logger.info("Built %-12s %9s rows", name, f"{len(table):,}")
    return tables


def generate_dataset(
    settings: Settings,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], pd.DataFrame]:
    """Return (clean tables, dirty tables, answer key), all from the one project seed."""
    # Two independent dice from one seed: changing the mess never reshuffles the world.
    world_seed, mess_seed = np.random.SeedSequence(settings.random_seed).spawn(2)
    clean = build_snapshot(settings, np.random.default_rng(world_seed))
    dirty, answer_key = make_messy(clean, settings.messiness, np.random.default_rng(mess_seed))
    logger.info("Mess-maker recorded %s changes", f"{len(answer_key):,}")
    return clean, dirty, answer_key


def write_dataset(
    clean: dict[str, pd.DataFrame],
    dirty: dict[str, pd.DataFrame],
    answer_key: pd.DataFrame,
    paths: Paths,
) -> None:
    """Save the messy tables as raw data, and the answer key plus clean tables beside it."""
    _write_tables(dirty, paths.raw_data)
    _write_tables(clean, paths.answer_key / "clean")
    paths.answer_key.mkdir(parents=True, exist_ok=True)
    answer_key.to_csv(paths.answer_key / "changes.csv", index=False)
    logger.info("Wrote answer key to %s", paths.answer_key)


def _write_tables(tables: dict[str, pd.DataFrame], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    logger.info("Wrote %d tables to %s", len(tables), folder)


def main() -> None:
    """Entry point: configure logging, build everything, write it to disk."""
    setup_logging()
    started = time.perf_counter()
    settings = load_settings()
    clean, dirty, answer_key = generate_dataset(settings)
    write_dataset(clean, dirty, answer_key, settings.paths)
    logger.info("Done in %.1f seconds", time.perf_counter() - started)
