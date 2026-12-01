"""Smoke tests: run the real commands end to end on a tiny world, the way a user would.

If these fail, a pipeline is broken even if every unit test passes:
a missing import, a wrong path, a crash between two steps.
"""

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest
import yaml

from claim_severity.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT
from claim_severity.data_generation.messiness import ANSWER_KEY_COLUMNS

TINY_WORLD = {"n_policies": 200, "n_claims": 500}


def run(command: str, config_file: Path) -> subprocess.CompletedProcess:
    """Run `python -m <command>` in a new process using the given settings file."""
    return subprocess.run(
        [sys.executable, "-m", command],
        env={**os.environ, "CLAIM_SEVERITY_CONFIG": str(config_file)},
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


def make_tiny_config(folder: Path) -> Path:
    """A copy of the real settings: tiny world, every path inside `folder`."""
    settings = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    settings["data_generation"].update(TINY_WORLD)
    settings["paths"] = {
        name: str(folder / Path(value).name) for name, value in settings["paths"].items()
    }
    config_file = folder / "tiny_settings.yaml"
    config_file.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return config_file


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """Run data generation once on a tiny world; tests that need its output ask for this."""
    folder = tmp_path_factory.mktemp("smoke")
    config_file = make_tiny_config(folder)
    result = run("claim_severity.data_generation", config_file)
    return {"folder": folder, "config": config_file, "result": result}


def test_data_generation_builds_a_tiny_dataset(generated):
    result = generated["result"]
    assert result.returncode == 0, result.stderr  # on failure, show the log
    assert "Done in" in result.stderr  # logs go to stderr, not stdout
    raw = generated["folder"] / "raw"
    assert len(list(raw.glob("*.csv"))) == 7
    assert 0 < len(pd.read_csv(raw / "claims.csv")) <= TINY_WORLD["n_claims"] * 1.1
    changes = pd.read_csv(generated["folder"] / "answer_key" / "changes.csv")
    assert list(changes.columns) == ANSWER_KEY_COLUMNS


@pytest.fixture(scope="module")
def loaded(generated):
    """Load the tiny dataset into the source systems once, after it has been generated."""
    result = run("claim_severity.source_systems", generated["config"])
    return {**generated, "result": result}


def test_source_systems_load_the_tiny_dataset(loaded):
    result = loaded["result"]
    assert result.returncode == 0, result.stderr
    raw_claims = pd.read_csv(loaded["folder"] / "raw" / "claims.csv")
    with closing(sqlite3.connect(loaded["folder"] / "claims.db")) as connection:
        landed = connection.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
    assert landed == len(raw_claims)
    assert (loaded["folder"] / "documents" / "index.csv").is_file()


def test_profiling_reports_on_the_loaded_database(loaded):
    result = run("claim_severity.profiling", loaded["config"])
    assert result.returncode == 0, result.stderr
    checks = pd.read_csv(loaded["folder"] / "reports" / "data_quality" / "checks.csv")
    assert checks["failing_rows"].sum() > 0  # the mess-maker's damage is found


@pytest.mark.parametrize(
    ("command", "run_first"),
    [
        ("claim_severity.source_systems", "data_generation"),
        ("claim_severity.profiling", "source_systems"),
    ],
)
def test_running_a_step_too_early_fails_clearly(command, run_first, tmp_path):
    result = run(command, make_tiny_config(tmp_path))
    assert result.returncode == 1
    assert run_first in result.stderr  # the message says what to run first
