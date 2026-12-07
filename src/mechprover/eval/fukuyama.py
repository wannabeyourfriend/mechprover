# FukuyamaBench (arXiv 2607.12771; .refs/ReactionMechanismReasoning, Apache-2.0) as UMR-Gym tasks, in the UMR
# study's setting: starting materials, ordered conditions and the observed product are given, and the agent builds
# the pathway with the executor. Scoring adds the benchmark's own ordered, label-aware checkpoint match.
#   uv run python -m mechprover.eval.fukuyama --out .work/fukuyama/tasks.jsonl.gz
# then, from adapters/umr-gym: uv run python -m umr_gym.main --tasks-file <that file> --output-dir ../../datasets/fukuyama
#
# Conversion of one case:
# - Inventory: the reference mechanism is replayed as a multiset of species. A reactant of a step that the current
#   species do not hold is a reagent added at that step (a later [H+], the second equivalent of a Grignard reagent);
#   every such reagent is present from the start, in one phase. The benchmark numbers atoms per step, not across
#   steps, so species are compared by structure and the inventory is renumbered.
# - Hydrogens: the executor moves only hydrogens with their own atom id. Which hydrogen a step moves cannot be
#   traced across the per-step numbering, so every hydrogen is explicit. Unlike the ABSynth start states, which make
#   only the transferred hydrogens explicit, this reveals nothing about the route.
# - Product: the species labeled "product" in the last mechanism step, else the recorded reaction product.
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

# The umr/0.9 importer, as for the ABSynth tasks: it declares metal centers and main-group elements outside the
# basic valence table (Si, Sn, Se, ...) the way the ABSynth start states do.
from mechanism_workbench.umr.v09.smiles import import_mapped_smiles
from rdkit import Chem, rdBase

from mechprover.env.executor import Session, render

ROOT = Path(__file__).resolve().parents[3]
CASES = ROOT / ".refs" / "ReactionMechanismReasoning" / "fukuyama_bench" / "mechanisms"
SCHEMA = "umr/0.9"


def side_mols(smiles: str) -> list[Chem.Mol]:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        raise ValueError(f"unparsable SMILES {smiles}")
    mol.UpdatePropertyCache(strict=False)
    return list(Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False))


def structure(mol: Chem.Mol) -> str:
    """Species identity across steps: canonical SMILES without atom numbers, explicit hydrogens or stereo."""
    copy = Chem.RWMol(mol)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(0)
    copy.UpdatePropertyCache(strict=False)
    with rdBase.BlockLogs():
        try:
            copy = Chem.RemoveHs(copy, sanitize=False)
        except Exception:  # a lone [H+] or H2 keeps its hydrogens
            pass
    return Chem.MolToSmiles(copy, isomericSmiles=False)


def inventory(steps: list[str]) -> Chem.Mol:
    """Starting inventory: first-step reactants and later reagents, renumbered, with every hydrogen explicit."""
    present, chosen = Counter(), []
    for rxn in steps:
        reactants, products = (side_mols(part) for part in rxn.split(">>"))
        for mol in reactants:
            key = structure(mol)
            if present[key]:
                present[key] -= 1
            else:
                chosen.append(mol)
        present.update(structure(mol) for mol in products)
    combined = chosen[0]
    for mol in chosen[1:]:
        combined = Chem.CombineMols(combined, mol)
    rw = Chem.RWMol(combined)
    for atom in rw.GetAtoms():
        atom.SetAtomMapNum(0)
    rw.UpdatePropertyCache(strict=False)
    heavy = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() != 1]
    for idx in heavy:  # implicit hydrogens become atoms of their own
        atom = rw.GetAtomWithIdx(idx)
        n = atom.GetTotalNumHs()
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(True)
        for _ in range(n):
            rw.AddBond(idx, rw.AddAtom(Chem.Atom(1)), Chem.BondType.SINGLE)
    order = heavy + [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 1]
    for number, idx in enumerate(order, start=1):  # heavy atoms first, then hydrogens
        rw.GetAtomWithIdx(idx).SetAtomMapNum(number)
    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    return mol


def start_document(state, view, case: str) -> dict:
    """A one-state umr/0.9 document holding the imported inventory in a single phase."""
    return {"schema_version": SCHEMA, "record_id": f"fukuyama-{case}", "revision": 1, "symbolic_mode": "disabled",
            "initial_state_id": state.state_id, "states": [state.model_dump(mode="json")],
            "views": [view.model_dump(mode="json")], "events": [], "analyses": [], "cycles": [],
            "evidence_exceptions": [], "resonance_transforms": [], "metadata": {},
            "phases": [{"phase_id": "fk.phase.0", "kind": "reaction", "status": "specified", "conditions": {},
                        "activate_atom_ids": [], "event_ids": [],
                        "evidence": [{"level": "inferred", "locations": [], "source": "FukuyamaBench",
                                      "note": "Every reagent of the reference mechanism is present from the start"}]}]}


def unmapped(smiles: str) -> str:
    params = Chem.SmilesParserParams()
    params.sanitize = False
    mol = Chem.MolFromSmiles(smiles, params)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    mol.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(mol)


def conditions_text(mechanism: dict) -> str:
    parts = [f"{c.get('role', '')}: {c.get('text') or c.get('smiles', '')}"
             + (f" (step {c['reaction_step']})" if c.get("reaction_step") else "")
             for rxn in mechanism["reactions"] for c in rxn.get("conditions", [])]
    return "; ".join(parts) or "not given"


def build(case_dir: Path) -> dict:
    """One task row in the format of the cleaning pipeline's tasks.jsonl.gz, for umr_gym.main."""
    case = case_dir.name
    mechanism = json.loads((case_dir / "mechanism.json").read_text())
    steps = [s["mapped_rxn"] for s in json.loads((case_dir / "mapped_rxn.json").read_text())["mechanism_rxn"]]
    if len(steps) != len(mechanism["mechanism"]):
        raise ValueError(f"{len(steps)} mapped steps for {len(mechanism['mechanism'])} mechanism steps")
    with rdBase.BlockLogs():
        state, view = import_mapped_smiles(Chem.MolToSmiles(inventory(steps)))
    start = start_document(state, view, case)
    session = Session(start, [])
    product = (".".join(p["smiles"] for p in mechanism["mechanism"][-1]["products"] if p.get("label") == "product")
               or ".".join(p["smiles"] for p in mechanism["reactions"][-1]["products"]))
    reference_steps = [[{"smiles": p["smiles"], "label": p.get("label")} for p in s["products"]]
                       for s in mechanism["mechanism"]]
    checkpoints = [[int(i) for i in line.split(",")]
                   for line in (case_dir / "ckpt.txt").read_text().split() if line.strip()]
    stereo = any(c in product for c in "@/\\")
    return {
        "task_id": f"fukuyama-{case}", "path_key": case, "split": "test_ood",
        "source": {"name": f"FukuyamaBench {case}", "conditions": conditions_text(mechanism),
                   "recorded_reactants_smiles": ".".join(unmapped(s) for s in steps[0].split(">>")[0].split("."))},
        "product_smiles": product, "intermediates": [], "steps": [], "oracle": [],
        "initial_state": render(session.views()[0]), "start": start,
        "tags": {"split": "test_ood", "extended_group": case[0], "n_events": float(len(steps)),
                 "source_family": "FukuyamaBench", "stereo_required": stereo, "presumed_material": False},
        "reference_extra": {"fukuyama": {"case": case, "steps": reference_steps, "checkpoints": checkpoints}},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FukuyamaBench cases as UMR-Gym task rows.")
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, failures = [], {}
    for case_dir in sorted(p for p in args.cases.iterdir() if (p / "mechanism.json").exists()):
        try:
            rows.append(build(case_dir))
        except Exception as exc:  # recorded per case: the report counts what converts and why the rest does not
            failures[case_dir.name] = f"{type(exc).__name__}: {exc}"[:300]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    report = {"converted": len(rows), "failed": len(failures), "failures": failures}
    args.out.with_suffix("").with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}))


if __name__ == "__main__":
    main()
