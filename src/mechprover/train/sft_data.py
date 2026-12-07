import argparse
import json
import tomllib
from collections import Counter
from pathlib import Path

# Only `train` feeds SFT: `dev` selects models, `train_extra` is held back, and held-out splits never train.
TRAIN_SPLITS = {"train"}
HELD_OUT = {"val_id", "test_id"}


def chat_messages(traj: dict) -> list[dict]:
    """ATIF steps -> chat messages with tool calls, tool results and reasoning.

    Tool-call arguments are objects, as Hugging Face chat templates expect: Qwen3.5 renders each one as a
    `<parameter=...>` block and cannot take the JSON string of the OpenAI wire format."""
    messages = []
    for step in traj["steps"]:
        if step["source"] in {"system", "user"}:
            messages.append({"role": step["source"], "content": step["message"]})
            continue
        message = {"role": "assistant", "content": step.get("message") or ""}
        if step.get("reasoning_content"):
            message["reasoning_content"] = step["reasoning_content"]
        calls = step.get("tool_calls") or []
        if calls:
            message["tool_calls"] = [{"id": c["tool_call_id"], "type": "function",
                                      "function": {"name": c["function_name"],
                                                   "arguments": c["arguments"]}}
                                     for c in calls]
        messages.append(message)
        for result in (step.get("observation") or {}).get("results", []):
            messages.append({"role": "tool", "tool_call_id": result["source_call_id"], "content": result["content"]})
    return messages


def trial_rewards(trial: Path) -> tuple[dict, str | None]:
    """Rewards and exception of a local-runner or Harbor trial."""
    result = json.loads((trial / "result.json").read_text())
    if "rewards" in result:
        return result["rewards"], result.get("exception")
    exception = result.get("exception_info")
    return (result.get("verifier_result") or {}).get("rewards") or {}, exception and exception.get("exception_type")


def task_dir_of(job: Path, trial: Path) -> Path:
    config = json.loads((job / "config.json").read_text())
    if config.get("runner") == "umr_gym.local":
        return Path(config["path"]) / trial.name.rsplit("__", 1)[0]
    return Path(json.loads((trial / "config.json").read_text())["task"]["path"])


def accepted_trials(jobs: list[Path], min_reward: float, stats: Counter):
    """Yields (job, trial, split, rewards, trajectory) of every train trial that reached min_reward."""
    for job in jobs:
        for trial in sorted(p for p in job.iterdir() if (p / "agent" / "trajectory.json").exists()):
            stats["trials"] += 1
            rewards, exception = trial_rewards(trial)
            if exception or rewards.get("reward", 0.0) < min_reward:
                stats["rejected"] += 1
                continue
            meta = tomllib.loads((task_dir_of(job, trial) / "task.toml").read_text())["metadata"]
            if meta["split"] in HELD_OUT:
                raise RuntimeError(f"{trial} is from held-out split {meta['split']}; it must never become training data")
            if meta["split"] not in TRAIN_SPLITS:
                stats[f"skipped_{meta['split']}"] += 1
                continue
            yield job, trial, meta["split"], rewards, json.loads((trial / "agent" / "trajectory.json").read_text())


def collect(jobs: list[Path], min_reward: float, per_task: int) -> tuple[list[dict], Counter]:
    stats, by_task = Counter(), {}
    for job, trial, split, rewards, traj in accepted_trials(jobs, min_reward, stats):
        record = {"task_id": trial.name.rsplit("__", 1)[0], "trial": f"{job.name}/{trial.name}",
                  "split": split, "teacher": traj["agent"].get("model_name"),
                  "harness": traj["extra"]["mode"], "rewards": rewards,
                  "n_calls": traj["extra"]["n_calls"], "tools": traj["agent"]["tool_definitions"],
                  "messages": chat_messages(traj)}
        by_task.setdefault(record["task_id"], []).append(record)
    records = []
    for task_records in by_task.values():
        # Shortest accepted routes first: fewer calls means fewer detours for the student to imitate.
        task_records.sort(key=lambda r: (r["n_calls"], r["trial"]))
        records += task_records[:per_task]
    stats["accepted"] = sum(len(v) for v in by_task.values())
    stats["kept"], stats["tasks"] = len(records), len(by_task)
    return records, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn verifier-accepted UMR-Gym rollouts into SFT chat data.")
    parser.add_argument("jobs", nargs="+", type=Path, help="Local-runner or Harbor job directories.")
    parser.add_argument("--out", type=Path, required=True, help="JSONL with messages, tools and provenance.")
    parser.add_argument("--min-reward", type=float, default=1.0, help="1.0 keeps full solves only.")
    parser.add_argument("--per-task", type=int, default=1, help="Trajectories kept per task.")
    args = parser.parse_args()
    records, stats = collect(args.jobs, args.min_reward, args.per_task)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
