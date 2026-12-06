import random
from pathlib import Path

import pytest
import yaml

from mechprover.data import bundle

ROOT = Path(__file__).resolve().parents[1]


def pytest_configure(config):
    # --basetemp (pyproject.toml) lives in the git-ignored scratch dir, which may have been cleaned.
    (ROOT / ".work").mkdir(exist_ok=True)


@pytest.fixture(scope="session")
def config():
    return yaml.safe_load((ROOT / "configs" / "data.yaml").read_text())


@pytest.fixture(scope="session")
def sample_records(config):
    """20 real priority routes: first one per kind of step field, then random ones."""
    recs = list(bundle.records(ROOT / config["bundle_root"], partitions={"priority"}))
    rng = random.Random(0)
    rng.shuffle(recs)
    probes = [
        lambda e: e.get("general_event") and not e.get("actions"),
        lambda e: e.get("template_id"),
        lambda e: e.get("rule_template"),
        lambda e: (e.get("conditions") or {}).get("local_geometry_hypotheses_v1"),
        lambda e: e.get("phase_id") == "abs.quench",
        lambda e: e["event_type"] in {"E1CB_ELIMINATION", "E1_ELIMINATION"},
        lambda e: e.get("direction") == "reverse",
    ]
    chosen = []
    for probe in probes:
        chosen.append(next(r for r in recs if r not in chosen and any(probe(e) for e in r["umr"]["events"])))
    chosen += [r for r in recs if r not in chosen][: 20 - len(chosen)]
    return chosen
