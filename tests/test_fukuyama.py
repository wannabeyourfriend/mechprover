import json
from collections import Counter

import pytest
from rdkit import Chem

from mechprover.eval.fukuyama import CASES, build
from mechprover.eval.fukuyama_matching import checkpoints_matched

pytestmark = pytest.mark.skipif(not CASES.exists(), reason="FukuyamaBench is fetched into .refs")
# Cases whose own reference products do not satisfy their checkpoints, so no answer can score on them. Of these,
# only C081 converts to a task.
UNSCORABLE = {"B042", "B127", "C069", "C081", "C093"}


def reference(case_dir):
    mechanism = json.loads((case_dir / "mechanism.json").read_text())
    steps = [[{"smiles": p["smiles"], "label": p.get("label")} for p in s["products"]] for s in mechanism["mechanism"]]
    checkpoints = [[int(i) for i in line.split(",")] for line in (case_dir / "ckpt.txt").read_text().split()]
    return steps, checkpoints


def test_reference_pathways_meet_their_checkpoints():
    failing = []
    for case_dir in sorted(p for p in CASES.iterdir() if (p / "ckpt.txt").exists()):
        steps, checkpoints = reference(case_dir)
        if checkpoints_matched([[p["smiles"] for p in s] for s in steps], steps, checkpoints) != len(checkpoints):
            failing.append(case_dir.name)
    assert set(failing) == UNSCORABLE


@pytest.mark.parametrize("case", ["A001", "A002", "A004", "B011", "C035"])
def test_conversion_holds_every_reagent_and_explicit_hydrogens(case):
    row = build(CASES / case)
    atoms = row["start"]["views"][0]["atoms"]
    inventory = Counter(a["element"] for a in atoms if a["element"] != "H")
    product = Chem.MolFromSmiles(row["product_smiles"], sanitize=False)
    assert not Counter(a.GetSymbol() for a in product.GetAtoms() if a.GetSymbol() != "H") - inventory
    assert all(a["hydrogens"] == 0 for a in atoms)  # every hydrogen is an atom of its own
    assert sorted(a["atom_id"] for a in atoms) == list(range(1, len(atoms) + 1))
    steps, checkpoints = reference(CASES / case)
    assert row["reference_extra"]["fukuyama"] == {"case": case, "steps": steps, "checkpoints": checkpoints}
