import argparse
import csv
import gzip
import hashlib
import json
import re
import tempfile
from collections import Counter
from contextlib import ExitStack
from io import TextIOWrapper
from pathlib import Path

from mechprover.env.executor import Session, Step
from mechprover.train.action_data import actions_for, mine
from mechprover.train.oracle_replay import verify_trajectory
from mechprover.train.prefix_teacher import Teacher, action_prefix, check_note, compact, teacher_messages
from mechprover.train.recursive_library import compress, mine_recursive
from mechprover.train.supervision import ASSISTANT, END, tokenize
from mechprover.train.umr_examples import examples
from umr_gym.actions import Actions
from umr_gym.harness import action_tools

STUDENT = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
DATA_REV = "c77382342605dc2c6620452070ebc56e51cde56e"
MANIFEST_SHA = "183595edd4a3609a539a6a968ce2acbf9717474029f648d35e4553bccc3c8323"
ARMS = ("primitive", "batch", "matched_batch", "skill", "recursive")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def frozen_data(args):
    folder = args.data
    manifest = folder / "manifest.json"
    if digest(manifest) != MANIFEST_SHA:
        raise ValueError(f"Expected mechprover-actions@{DATA_REV}")
    files = json.loads(manifest.read_text())["files"]
    for name in ("primitive.jsonl.gz", "skill.jsonl.gz", "library.json", "train_order.csv"):
        if digest(folder / name) != files[name]:
            raise ValueError(f"Unexpected digest for {name}")
    with (folder / "train_order.csv").open(encoding="utf-8-sig") as f:
        groups = {r["task_id"]: r["group"] for r in csv.DictReader(f)}
    if len(groups) != 4475:
        raise ValueError("Incomplete training manifest")
    tasks = {r["task_id"]: r for r in records(args.tasks) if r["split"] == "train"}
    if set(tasks) != set(groups) or any(str(t["tags"]["extended_group"]) != groups[k] for k, t in tasks.items()):
        raise ValueError("Unexpected train split or extended groups")
    keys, library, _ = mine(tasks.values(), args.k)
    if dict(list(library.items())[:16]) != json.loads((folder / "library.json").read_text()):
        raise ValueError("Re-mined pair definitions differ from frozen Skill-16")
    nested = {}
    if "recursive" in args.arms:
        if args.k != 16:
            raise ValueError("Recursive-32 uses the frozen K16 pair library")
        nested = mine_recursive(records(folder / "skill.jsonl.gz"), groups, library, count=16)
        if len(nested) != 32:
            raise ValueError("Insufficient cross-group support for Recursive-32")

    def aligned():
        for key, r in zip(groups, records(folder / "primitive.jsonl.gz"), strict=True):
            if r["task_id"] != key or r["action_space"] != "primitive":
                raise ValueError(f"Misaligned primitive input at {key}")
            yield tasks[key], r

    return aligned(), keys, library, nested, {}


def encode(task, primitive, arm, keys, library, nested):
    mode = "batch" if arm == "matched_batch" else arm
    selected = nested if mode == "recursive" else library if mode == "skill" else {}
    actions = Actions(mode, selected)
    base = Actions("skill", library) if arm in ("recursive", "matched_batch") else actions
    calls = list(actions_for(task, base, keys))
    if arm == "recursive":
        calls = compress(calls, nested)
    src = primitive["messages"]
    messages = [{"role": "system", "content": actions.system(128)}, src[1]]
    for end, name, args in calls:
        if arm == "matched_batch" and name == "umr_macro":
            name, args = "umr_batch", {"steps": base.expand(name, args)}
        obs = src[2 * end + 1]
        call = {"id": obs["tool_call_id"], "type": "function", "function": {"name": name, "arguments": args}}
        messages.extend([{"role": "assistant", "content": "", "tool_calls": [call]}, obs])
    messages.extend(src[-2:])
    record = {**primitive, "action_space": arm, "messages": messages, "tools": action_tools(actions)}
    verify_trajectory(record, task, selected)
    return record, selected


def boundaries(record, library):
    arm = record["action_space"]
    actions = Actions("batch" if arm == "matched_batch" else arm, library)
    start = 0
    for i in range(2, len(record["messages"]) - 2, 2):
        fn = record["messages"][i]["tool_calls"][0]["function"]
        name, args = fn["name"], fn["arguments"]
        width = 1 if name == "umr_step" else len(actions.expand(name, args))
        yield i, start, start + width, fn
        start += width


def bond_changes(task):
    session = Session(task["start"], [Step.model_validate(s) for s in task["steps"]])
    views = session.views()
    labels = {a.atom_id: f"{a.element}{a.atom_id}" for a in views[0].atoms}
    orders = [{tuple(sorted((b.a, b.b))): b.order for b in view.bonds} for view in views]
    return [{f"{labels[a]}-{labels[b]}": [before.get((a, b), 0), after.get((a, b), 0)]
             for a, b in sorted(before.keys() | after.keys()) if before.get((a, b)) != after.get((a, b))}
            for before, after in zip(orders, orders[1:])]


def explain(task, primitive, record, library, teacher, notes):
    trace = []
    src = primitive["messages"]
    changes = bond_changes(task)
    for _, start, end, fn in boundaries(record, library):
        for j in range(start, end):
            state = task["initial_state"] if j == 0 else src[2 * j + 1]["content"]
            step = src[2 * j + 2]["tool_calls"][0]["function"]["arguments"]
            messages = teacher_messages(task, state, fn, step, j - start, end - start, changes[j])
            if teacher is None:
                result = {"explanation": check_note(notes[task["task_id"]][j]),
                          "model": None, "provider": "UMR catalogue"}
            else:
                result = teacher.generate(messages)
                # Both endpoints of every change must be named with atom labels; the wording itself needs human review.
                labels = set(re.findall(r"\b([A-Z][a-z]?)[:]?(\d+)\b", result["explanation"]))
                mentioned = {symbol + number for symbol, number in labels}
                missing = {atom for pair in changes[j] for atom in pair.split("-")} - mentioned
                if missing:
                    raise ValueError(f"Missing atom labels {sorted(missing)} in {result['request_sha256']}")
            trace.append({"task_id": task["task_id"], "arm": record["action_space"], "index": j,
                          "bond_orders": changes[j],
                          "start": start, "end": end, "prefix": messages[-1]["content"], **result})
    return trace


def augment(task, record, library, trace, shared, keep_prefix, backend):
    messages = list(record["messages"])
    if len(trace) != len(task["steps"]):
        raise ValueError("Missing or extra explanation")
    for i, start, end, fn in boundaries(record, library):
        items = trace[start:end]
        for j, t in enumerate(items, start):
            expected = (j, j + 1, "primitive") if shared else (start, end, record["action_space"])
            if (t["task_id"] != task["task_id"] or t["index"] != j
                    or (t["start"], t["end"], t["arm"]) != expected
                    or (not shared and t["prefix"] != action_prefix(fn))
                    or t["model"] != trace[0]["model"]):
                raise ValueError("Inconsistent teacher trace boundaries")
        text = " ".join(check_note(t["explanation"]) for t in items)
        if keep_prefix:
            text = action_prefix(fn) + " " + text
        messages[i] = {**messages[i], "reasoning_content": text}
    output = {**record, "messages": messages, "synthesis": {"backend": backend,
              "model": trace[0]["model"], "student_action_prefix": keep_prefix, "shared_primitive": shared}}
    verify_trajectory(output, task, library)
    return output


def preview(record, tokenizer):
    arm = record["action_space"]
    lines = [f"## {arm}", "", "The system message, user task and tool feedback are masked.",
             "The assistant explanation, function call and turn terminator receive loss.", ""]
    for message in record["messages"][2:]:
        if message["role"] == "assistant":
            fn = message["tool_calls"][0]["function"]
            lines.extend(["**Assistant**", ""])
            note = message.get("reasoning_content")
            if note:
                lines.extend([note.replace("\n", "\n\n"), ""])
            lines.extend(["~~~json", compact(fn), "~~~", ""])
        else:
            lines.extend(["**Tool**  " + message["content"].splitlines()[0], ""])
    if tokenizer:
        text = tokenizer.apply_chat_template(record["messages"], tools=record["tools"], tokenize=False)
        lines.extend(["<details><summary>Full student input, including masked context</summary>", "",
                      "~~~~text", text, "~~~~", "", "</details>", ""])
    return "\n".join(lines)


def supervision_counts(record, tokenizer):
    # Check every assistant turn against the trainer's own labels; tool feedback must not be supervised.
    encoded = tokenize(record, tokenizer)
    ids = [x for x in encoded["labels"] if x != -100]
    text = tokenizer.apply_chat_template(record["messages"], tools=record["tools"], tokenize=False)
    turns = [text[m.end():text.index(END, m.end()) + len(END)] for m in ASSISTANT.finditer(text)]
    if tokenizer.decode(ids, skip_special_tokens=False) != "".join(turns):
        raise ValueError("Assistant loss mask does not match template")
    for body, msg in zip(turns, record["messages"][2::2], strict=True):
        fn = msg["tool_calls"][0]["function"]["name"]
        if f"<function={fn}>" not in body or (fn != "finish" and msg["reasoning_content"] not in body):
            raise ValueError("Chat template lost explanation or action")
    if len(encoded["input_ids"]) > 32768:
        raise ValueError(f"{record['task_id']} exceeds student context. No truncation performed.")
    return {"context_tokens": len(encoded["input_ids"]), "loss_tokens": len(ids)}


def run(args):
    if args.out.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.out}")
    public = args.data is None
    if not public and args.backend == "umr":
        raise ValueError("Catalogue explanations only apply to public UMR examples")
    if public:
        if args.k != 16:
            raise ValueError("Public examples use a 16-entry demo library")
        rows, keys, library, nested, notes = examples(args.umr_root)
    else:
        rows, keys, library, nested, notes = frozen_data(args)
    tokenizer = None
    if args.count_tokens:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(STUDENT, revision=REVISION)
    revisions = json.loads(args.revisions.read_text()) if args.revisions else {}
    if not isinstance(revisions, dict) or (revisions and args.backend == "umr"):
        raise ValueError("Revisions require teacher request hashes mapped to review guidance")
    teacher = None if args.backend == "umr" else Teacher(
        args.backend, args.cache, args.max_tokens, args.max_requests, revisions)
    shared = args.shared_primitive or (public and teacher is None)
    summary = {"backend": args.backend, "source": "UMR public examples" if public else "mechprover-actions",
               "demo_only": public, "student_action_prefix": args.student_prefix, "shared_primitive": shared,
               "teacher_explanations": 0, "arms": {k: Counter() for k in args.arms}, "tasks": [],
               "teacher_cost_usd": 0.0, "max_tokens": args.max_tokens, "temperature": 0.2,
               "flat_library_size": len(library), "recursive_library_size": len(nested)}
    if not public:
        summary.update(data_revision=DATA_REV, tasks_sha256=digest(args.tasks))
    if tokenizer:
        summary.update(tokenizer=STUDENT, tokenizer_revision=REVISION)
    wanted = set(args.task_id or [])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=args.out.parent, prefix=f".{args.out.name}-"))
    samples = []
    with ExitStack() as stack:
        def output(name):
            stream = gzip.GzipFile(staging / f"{name}.jsonl.gz", mode="wb", mtime=0)
            return stack.enter_context(TextIOWrapper(stream, encoding="utf-8"))
        traces = output("traces")
        files = {arm: output(arm) for arm in args.arms}
        for task, primitive in rows:
            key = task["task_id"]
            if wanted and key not in wanted:
                continue
            verify_trajectory(primitive, task, {})
            variants = {arm: encode(task, primitive, arm, keys, library, nested) for arm in args.arms}
            sources = {"primitive": (primitive, {})} if shared else variants
            explanations = {}
            for arm, (record, menu) in sources.items():
                trace = explain(task, primitive, record, menu, teacher, notes)
                explanations[arm] = trace
                for item in trace:
                    traces.write(compact(item) + "\n")
                    if teacher:
                        summary["teacher_explanations"] += 1
                        summary["teacher_cost_usd"] += item["usage"].get("cost") or 0
            for arm, (record, menu) in variants.items():
                trace = explanations["primitive" if shared else arm]
                example = augment(task, record, menu, trace, shared, args.student_prefix, args.backend)
                stats = summary["arms"][arm]
                stats.update(m["tool_calls"][0]["function"]["name"] for m in example["messages"][2::2])
                stats.update(routes=1, primitive_steps=len(task["steps"]), decisions=len(example["messages"])//2-2)
                if tokenizer:
                    stats.update(supervision_counts(example, tokenizer))
                if not summary["tasks"]:
                    samples.append(preview(example, tokenizer))
                files[arm].write(json.dumps(example, ensure_ascii=False, separators=(",", ":")) + "\n")
            summary["tasks"].append(key)
            if len(summary["tasks"]) == (len(wanted) or args.limit):
                break
    if not summary["tasks"] or wanted - set(summary["tasks"]):
        raise ValueError("Empty input or missing train task(s)")
    heading = f"# {summary['tasks'][0]} · {args.backend}\n\n"
    (staging / "examples.md").write_text(heading + "\n".join(samples), encoding="utf-8")
    if "skill" in args.arms:
        (staging / "library.json").write_text(json.dumps(library, indent=2) + "\n")
    if "recursive" in args.arms:
        (staging / "recursive_library.json").write_text(json.dumps(nested, indent=2) + "\n")
    if teacher:
        if teacher.revised != set(revisions):
            raise ValueError("Requested revisions do not match these teacher inputs")
        summary["revised_explanations"] = len(teacher.revised)
        summary["cache_hits"] = teacher.cache_hits
        summary["api_attempts"] = args.max_requests - teacher.remaining
        summary["teacher_cost_usd"] = round(summary["teacher_cost_usd"], 9)
        summary["new_cost_usd"] = round(teacher.new_cost, 9)
    summary["files"] = {p.name: digest(p) for p in sorted(staging.iterdir())}
    (staging / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    staging.rename(args.out)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("files", "tasks")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Generate verified UMR SFT data with a fixed action prefix.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--umr-root", type=Path, default=Path("vendor/UMR-Language"))
    parser.add_argument("--data", type=Path, help="Pinned actions snapshot. Omit for public UMR examples.")
    parser.add_argument("--tasks", type=Path, default=Path("outputs/clean/v1/tasks.jsonl.gz"))
    parser.add_argument("--cache", type=Path, default=Path(".work/prefix-cache"))
    parser.add_argument("--revisions", type=Path, help="JSON mapping original request_sha256 to review guidance")
    parser.add_argument("--backend", choices=("umr", "openrouter", "vllm"), default="umr")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["primitive", "skill", "recursive"])
    parser.add_argument("--k", type=int, choices=(16, 32, 64), default=16)
    parser.add_argument("--student-prefix", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shared-primitive", action="store_true")
    parser.add_argument("--count-tokens", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-requests", type=int, default=48)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task-id", action="append", help="Repeat to select multiple train tasks")
    selection.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    if min(args.limit, args.max_requests, args.max_tokens) < 1 or len(set(args.arms)) != len(args.arms):
        parser.error("Require positive limits and unique arms")
    run(args)


if __name__ == "__main__":
    main()
