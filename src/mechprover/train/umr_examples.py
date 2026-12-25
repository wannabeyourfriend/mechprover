import hashlib
import json
from pathlib import Path

from mechprover.env.executor import Session, gold_steps, render, species, start_document
from mechprover.env.tool import describe, step_argv
from mechprover.env.verifier import reference_record
from mechprover.train.action_data import actions_for, mine
from mechprover.train.oracle_replay import verify_trajectory
from mechprover.train.recursive_library import mine_compositions
from umr_gym.actions import Actions
from umr_gym.harness import action_tools, observation, step_arguments

DEMO_IDS = ("toc-173", "toc-169", "toc-277")


def _turn(index: int, name: str, arguments: dict, result: str) -> list[dict]:
    call = {"id": f"call-{index}", "type": "function", "function": {"name": name, "arguments": arguments}}
    return [{"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": result}]


def _example(root: Path, entry: dict) -> tuple[dict, dict, list[str]]:
    program, = entry["programs"]
    content = (root / program["path"]).read_bytes()
    if (not program["strict"] or program["status"] != "passed" or entry["book"] != "li"
            or hashlib.sha256(content).hexdigest() != program["sha256"]):
        raise ValueError(f"Invalid public demo program for {entry['id']}")
    document = json.loads(content)
    task_id = "umr-" + entry["id"]
    start = start_document(document, task_id)
    steps = gold_steps(document)
    views = Session(start, steps).views()
    # The catalogue does not mark a main product, so the target is the full final state with byproducts and spectators.
    product = ".".join(species(views[-1], True))
    initial = render(views[0])
    source = {
        "dataset": "UMR 1.0 named-reaction data and programs",
        "credit": "Sirui Shao, Haichuan Tan and UMR contributors",
        "url": "https://github.com/SrCO3/UMR-Language/tree/v1.0.0/named-reactions",
        "license": "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/",
        "reference": f"Jie Jack Li, Name Reactions, 4th ed., Springer, 2009, p. {entry['page']}",
        "id": entry["id"], "name": entry["name"], "path": program["path"], "sha256": program["sha256"],
        "adaptation": "Converted to UMR tool calls with the full replayed endpoint as target. "
                      "Original event order, substrate and actions retained.",
        "evidence": [event.get("evidence", []) for event in document["events"]],
    }
    oracle = [step_argv(step) for step in steps]
    task = {
        **reference_record(start, product, views[1:-1]),
        "task_id": task_id, "split": "train", "source": source, "initial_state": initial,
        "tags": {"demo_only": True, "extended_group": entry["id"], "n_events": len(steps)},
        "steps": [s.model_dump(exclude_defaults=True) for s in steps], "oracle": oracle,
    }
    actions = Actions("primitive", {})
    user = ("Reconstruct the mechanism with the UMR executor. The target includes every final species. "
            "Use the atom numbers in the starting inventory.\n\n"
            f"- Recorded product: `{product}`\n\n## Starting inventory\n\n{initial}")
    messages = [{"role": "system", "content": actions.system(128)}, {"role": "user", "content": user}]
    session = Session(start)
    for i, step in enumerate(steps, 1):
        accepted, reason = session.try_step(step)
        if not accepted:
            raise ValueError(f"{task_id}: step {i} rejected: {reason}")
        result = observation(f"ACCEPTED as step {i}.\n{describe(session, product)}")
        messages.extend(_turn(i, "umr_step", step_arguments(oracle[i - 1]), result))
    messages.extend(_turn(len(steps) + 1, "finish", {}, "Episode finished."))
    record = {
        "task_id": task_id, "split": "train", "source": "public_umr_oracle_actions", "demo_only": True,
        "provenance": source, "action_space": "primitive", "messages": messages, "tools": action_tools(actions),
    }
    verify_trajectory(record, task, {})
    return task, record, [event["explanation"] for event in document["events"]]


def _catalogue_libraries(root, entries):
    # Public examples are mined only from the bundled strict JSON programs; their IDs are separate from the private library.
    rows = []
    for entry in entries:
        for program in entry["programs"]:
            if not (program["strict"] and program["status"] == "passed" and program["path"].endswith(".json")):
                continue
            content = (root / program["path"]).read_bytes()
            if hashlib.sha256(content).hexdigest() != program["sha256"]:
                raise ValueError(f"Invalid catalogue digest for {entry['id']}")
            steps = gold_steps(json.loads(content))
            rows.append({"task_id": entry["id"], "split": "train", "tags": {"extended_group": entry["id"]},
                         "oracle": [step_argv(s) for s in steps],
                         "steps": [s.model_dump(exclude_defaults=True) for s in steps]})
    keys, library, _ = mine(rows, 16)
    keys = {key: "D" + name[1:] for key, name in keys.items()}
    library = {"D" + name[1:]: value for name, value in library.items()}
    actions = Actions("skill", library)
    streams = ((row["task_id"], row["task_id"], list(actions_for(row, actions, keys))) for row in rows)
    return keys, library, mine_compositions(streams, library, count=16)


def examples(root: Path):
    """Build public demo trajectories and a separate library from the vendored catalogue."""
    catalog = json.loads((root / "named-reactions/catalog.json").read_text())
    entries = {entry["id"]: entry for entry in catalog}
    rows = []
    explanations = {}
    for key in DEMO_IDS:
        task, record, notes = _example(root, entries[key])
        rows.append((task, record))
        explanations[task["task_id"]] = notes
    return rows, *_catalogue_libraries(root, catalog), explanations
