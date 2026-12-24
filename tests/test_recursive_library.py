import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import pytest

from mechprover.train.recursive_library import compress, mine_recursive

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".work/mechprover-v2/release/actions"


def functions(row):
    return [m["tool_calls"][0]["function"] for m in row["messages"][2:-2:2]]


@pytest.mark.skipif(not DATA.is_dir(), reason="Requires the private frozen MechProver action dataset")
def test_recursive_mining_and_expansion(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "adapters/umr-gym/src"))
    from umr_gym.actions import Actions

    with (DATA / "train_order.csv").open(encoding="utf-8-sig") as stream:
        groups = {row["task_id"]: row["group"] for row in csv.DictReader(stream)}
    flat = json.loads((DATA / "library.json").read_text())
    with gzip.open(DATA / "skill.jsonl.gz") as stream:
        library = mine_recursive(map(json.loads, stream), groups, flat)
    assert len(flat) == 16 and len(library) == 32
    actions = Actions("recursive", library)
    assert Counter(actions.width(key) for key in library) == {2: 16, 4: 11, 6: 4, 8: 1}

    totals = Counter()
    with gzip.open(DATA / "skill.jsonl.gz") as skills, gzip.open(DATA / "primitive.jsonl.gz") as originals:
        for skill, primitive in zip(map(json.loads, skills), map(json.loads, originals), strict=True):
            assert skill["task_id"] == primitive["task_id"]
            calls, end = [], 0
            for fn in functions(skill):
                end += 2 if fn["name"] == "umr_macro" else 1
                calls.append((end, fn["name"], fn["arguments"]))
            merged = compress(calls, library)
            expanded = []
            for end, name, args in merged:
                expanded.extend([args] if name == "umr_step" else actions.expand(name, args))
                assert end == len(expanded)
            assert expanded == [fn["arguments"] for fn in functions(primitive)]
            totals.update(tasks=1, flat=len(calls), recursive=len(merged), changed=int(calls != merged))
    assert totals == {"tasks": 4475, "flat": 10851, "recursive": 10320, "changed": 375}

    with pytest.raises(ValueError, match="training Skill"):
        mine_recursive([primitive], groups, flat)
    assert mine_recursive([skill, skill], groups, flat) == flat
