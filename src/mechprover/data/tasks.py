from dataclasses import dataclass

from mechprover.env.executor import Session, gold_steps, start_document
from mechprover.env.verifier import reference_record


@dataclass
class TaskMaterial:
    """Everything one route contributes to a UMR-Gym task; `reference` goes only into tests/."""

    task_id: str
    task: dict          # environment/task.json: start document and known product, visible to the agent
    reference: dict     # tests/reference.json: reference intermediates, hidden from the agent
    steps: list         # reference route as Steps, for the oracle and cold-start data
    source: dict        # recorded reactants, conditions, product, for the instruction
    views: list         # LewisViews of the initial state and after each reference step


def task_id_of(record: dict) -> str:
    """Stable, registry-safe task id: source line plus the first 12 hex digits of the document hash."""
    line, digest = record["path_key"].split("-", 1)
    return f"absynth-{line}-{digest[:12]}"


def build(record: dict) -> TaskMaterial:
    tid = task_id_of(record)
    umr = record["umr"]
    start = start_document(umr, tid)
    steps = gold_steps(umr)
    views = Session(start, steps).views()
    product = record["source"]["recorded_product_smiles"]
    return TaskMaterial(
        task_id=tid,
        task={"task_id": tid, "start": start, "product_smiles": product},
        reference=reference_record(start, product, views[1:-1]),
        steps=steps,
        source=record["source"],
        views=views,
    )
