# FukuyamaBench's label-aware checkpoint match, copied from ReactionMechanismReasoning (eval/matching.py and
# compare_pathways_with_checkpoints in eval/eval_infer_pathway.py; Apache License 2.0, see
# .refs/ReactionMechanismReasoning/LICENSE). Only the inputs differ: predicted steps come from replaying a UMR route.
from collections.abc import Sequence

from rdkit import Chem


def canonicalize_smiles(smiles: str | None) -> str | None:
    if not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None
    except Exception:
        return None


def canonicalize_smiles_set(smiles_list: Sequence[str]) -> set:
    return {canon for canon in map(canonicalize_smiles, smiles_list) if canon}


def heavy_atom_count(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    return 0 if mol is None else mol.GetNumHeavyAtoms()


def select_required_species(gt_products: list[dict]) -> list[str]:
    """Species labeled intermediate, else those labeled product, else the largest species."""
    intermediates = [p["smiles"] for p in gt_products if p.get("label") == "intermediate" and p.get("smiles")]
    if intermediates:
        return intermediates
    products = [p["smiles"] for p in gt_products if p.get("label") == "product" and p.get("smiles")]
    if products:
        return products
    candidates = [p["smiles"] for p in gt_products if p.get("smiles")]
    if not candidates:
        return []
    return [sorted(candidates, key=lambda s: (-heavy_atom_count(s), canonicalize_smiles(s) or s))[0]]


def match_step(pred_products: Sequence[str], gt_products: list[dict]) -> bool:
    """Lenient (label-aware) match: required species <= predicted species <= the step's product set."""
    pred_canon = canonicalize_smiles_set(pred_products)
    gt_canon = canonicalize_smiles_set([p["smiles"] for p in gt_products if p.get("smiles")])
    if not pred_canon or not gt_canon:
        return False
    if pred_canon == gt_canon:
        return True
    if not pred_canon.issubset(gt_canon):
        return False
    required = canonicalize_smiles_set(select_required_species(gt_products))
    return bool(required) and required.issubset(pred_canon)


def checkpoints_matched(pred_pathway: list[list[str]], gt_steps: list[list[dict]],
                        checkpoints: list[list[int]]) -> int:
    """Checkpoints matched in order; each may be met by any of its equivalent reference steps."""
    matched, pred_idx = 0, 0
    for step_ids in checkpoints:
        candidates = [gt_steps[i - 1] for i in step_ids if 0 < i <= len(gt_steps)]
        search_start, found = pred_idx, False
        while pred_idx < len(pred_pathway) and not found:
            found = any(match_step(pred_pathway[pred_idx], gt) for gt in candidates)
            pred_idx += 1
        if found:
            matched += 1
        else:
            pred_idx = search_start  # a failed checkpoint must not consume predicted steps
    return matched
