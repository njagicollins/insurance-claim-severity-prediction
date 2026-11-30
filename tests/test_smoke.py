"""Smoke test: run the real command end to end on a tiny world, the way a user would.

If this fails, the pipeline is broken even if every unit test passes:
a missing import, a wrong path, a crash between two steps.
"""

import os
import subprocess
import sys

import pandas as pd
import yaml

from claim_severity.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT
from claim_severity.data_generation.messiness import ANSWER_KEY_COLUMNS

TINY_WORLD = {"n_policies": 200, "n_claims": 500}


def test_the_command_builds_a_tiny_dataset(tmp_path):
    # A copy of the real settings: tiny world, every path inside a throwaway folder.
    settings = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    settings["data_generation"].update(TINY_WORLD)
    settings["paths"] = {name: str(tmp_path / name) for name in settings["paths"]}
    config_file = tmp_path / "tiny_settings.yaml"
    config_file.write_text(yaml.safe_dump(settings), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "claim_severity.data_generation"],
        env={**os.environ, "CLAIM_SEVERITY_CONFIG": str(config_file)},
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr  # on failure, show the log
    assert "Done in" in result.stderr  # logs go to stderr, not stdout
    raw = tmp_path / "raw_data"
    assert len(list(raw.glob("*.csv"))) == 7
    assert 0 < len(pd.read_csv(raw / "claims.csv")) <= TINY_WORLD["n_claims"] * 1.1
    changes = pd.read_csv(tmp_path / "answer_key" / "changes.csv")
    assert list(changes.columns) == ANSWER_KEY_COLUMNS
