import importlib.util
from collections.abc import Iterator
from functools import cache
from pathlib import Path

# The bundle labels source families in Chinese; escapes keep the repository ASCII.
SOURCE_FAMILY = {"protection": "\u4fdd\u62a4", "deprotection": "\u53bb\u4fdd\u62a4"}


@cache
def tools(root: Path):
    """Load the bundle's own tools/bundle.py (index, integrity check, replay helpers)."""
    spec = importlib.util.spec_from_file_location("absynth_bundle_tools", root / "tools" / "bundle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def index(root: Path) -> list[dict]:
    return tools(root).read_index(root)


def document_replay(root: Path, record: dict) -> tuple[dict, object]:
    """The formal, endpoint and mapped-inventory checks of tools/bundle.py replay.

    The original ends by writing the executor path relative to the bundle root. Our executor is the
    pinned UMR-Language checkout (identical code), so this reuses its helpers without that field.
    """
    from rdkit import Chem, rdBase

    from mechanism_workbench.umr.v09.smiles import to_rdkit
    from mechprover.env.executor import VERSIONS, run

    t = tools(root)
    document = VERSIONS[record["umr"]["schema_version"]][0].model_validate(record["umr"])
    result = run(document)
    formal = (result.status == "passed" and result.execution_complete
              and result.workflow_completion == "declared_sequence_complete"
              and len(result.events) == len(document.events)
              and all(e.get("atomic_commit") and e.get("execution_mode") == "electron_actions" for e in result.events))
    summary = {"formal": "passed" if formal else "failed", "errors": result.errors}
    if not formal:
        return {**summary, "status": "formal_failure"}, result
    with rdBase.BlockLogs():
        mol = to_rdkit(t.archived_terminal(document, result, record["replay"]["trace"]))
        Chem.SanitizeMol(mol)
        inventory = sorted((t.chem_key(p), sorted(a.GetAtomMapNum() for a in p.GetAtoms()))
                           for p in Chem.GetMolFrags(mol, asMols=True))
        target = Chem.MolFromSmiles(record["source"]["recorded_product_smiles"])
        if target is None:
            raise ValueError("The reference product could not be parsed.")
        endpoint = t.chem_key(target) in {s for s, _ in inventory}
        inventory_ok = t.digest(inventory) == record["replay"]["inventory_sha256"]
    return {**summary, "status": "passed" if endpoint and inventory_ok else "mismatch",
            "endpoint_matches": endpoint, "inventory_matches": inventory_ok}, result


def records(root: Path, keys: set[str] | None = None, partitions: set[str] | None = None) -> Iterator[dict]:
    """Yield records in shard order; keys or partitions restrict which shards are read."""
    rows = [r for r in index(root)
            if (keys is None or r["path_key"] in keys) and (partitions is None or r["partition"] in partitions)]
    wanted = {r["path_key"] for r in rows}
    for shard in sorted({r["shard"] for r in rows}):
        for record in tools(root).iter_records(root, shard):
            if record["path_key"] in wanted:
                yield record
