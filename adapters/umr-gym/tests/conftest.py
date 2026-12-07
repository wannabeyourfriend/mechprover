import gzip
import json
import random

import pytest

from umr_gym.adapter import DEFAULT_TASKS, REPO, UMRGymAdapter


def pytest_configure(config):
    # --basetemp (pyproject.toml) lives in the git-ignored scratch dir, which may have been cleaned.
    (REPO / ".work").mkdir(exist_ok=True)


@pytest.fixture(scope="session")
def rows():
    """Real train-side rows of the P1 task table: shortest, longest and a random sample of routes."""
    with gzip.open(DEFAULT_TASKS, "rt") as handle:
        train = [r for r in map(json.loads, handle) if r["split"] == "train"]
    by_length = sorted(train, key=lambda r: (len(r["oracle"]), r["task_id"]))
    return by_length[:2] + by_length[-2:] + random.Random(0).sample(by_length, 4)


@pytest.fixture(scope="session")
def task_dirs(rows, tmp_path_factory):
    out = tmp_path_factory.mktemp("tasks")
    adapter = UMRGymAdapter(output_dir=out, network_mode="no-network")
    return {row["task_id"]: adapter.write_task(row) for row in rows}
