import argparse
import asyncio
import json
import os
import shlex
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from umr_gym.adapter import REPO
from umr_gym.actions import Actions, task_text
from umr_gym.agent import REQUEST_TIMEOUT, litellm_completer, trajectory, write_trajectory
from umr_gym.harness import (BUDGET, MAX_ROLLBACKS, ToolUnavailable, command_argv, observation, run_episode,
                             step_argv)

# The project venv holds the executor; the same `umr` command and verifier run in the task image.
UMR = REPO / ".venv" / "bin" / "umr"
PYTHON = REPO / ".venv" / "bin" / "python"
MODES = {"umr-tools": "umr", "umr-direct": "direct"}
# Jobs started before these options existed ran without rollbacks, without a final-answer turn, and without force-close.
LEGACY = {"max_rollbacks": 0, "final_answer": False, "force_close_thinking": False, "loop_detect": False}
NOT_EXECUTED = ("Not run:", "Invalid call", "Episode finished.", "Tool error:")


async def run_process(argv: list[str], env: dict[str, str] | None = None, timeout: int = 300) -> tuple[str, str, int]:
    process = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE,
                                                   stderr=asyncio.subprocess.PIPE, env=env)
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
    except TimeoutError:
        process.kill()
        await process.wait()
        return "", f"Command timed out after {timeout} s.", 124
    return stdout.decode(), stderr.decode(), process.returncode


class LocalBackend:
    """Runs `umr` in a work directory on this host instead of a sandbox; the model never gets a shell."""

    def __init__(self, app: Path, timeout: int):
        self.app, self.timeout = app, timeout
        self.env = {**os.environ, "UMR_WORKDIR": str(app)}

    async def execute(self, argv: list[str]) -> str:
        stdout, stderr, code = await run_process([str(UMR), *argv], self.env, self.timeout)
        # A rejected step exits 1 with the executor's answer; a timeout or a traceback means `umr` itself failed.
        if code == 124 or "Traceback (most recent call last)" in stderr:
            raise ToolUnavailable(observation(stdout, stderr)[-2000:])
        return observation(stdout, stderr)

    async def submit(self, steps: list[list[str]]) -> str:
        path = self.app.parent / "submission.json"
        path.write_text(json.dumps({"steps": steps}))
        return await self.execute(["submit", str(path)])


async def verify(task_dir: Path, app: Path, out: Path) -> dict:
    """The task's own verifier (tests/test.sh runs the same command) on the route left in `app`."""
    out.mkdir(parents=True, exist_ok=True)
    _, stderr, code = await run_process([str(PYTHON), "-m", "mechprover.env.verifier", "--reference",
                                         str(task_dir / "tests" / "reference.json"), "--route", str(app / "route.json"),
                                         "--out", str(out)])
    if code != 0:
        raise RuntimeError(f"verifier failed for {task_dir.name}: {stderr[-500:]}")
    return json.loads((out / "reward.json").read_text())


def tasks_in(path: Path, task_ids: list[str] | None, limit: int | None) -> list[Path]:
    tasks = sorted(p for p in path.iterdir() if (p / "task.toml").exists())
    if task_ids:
        tasks = [t for t in tasks if t.name in set(task_ids)]
    return tasks[:limit] if limit else tasks


async def run_trial(task_dir: Path, trial_dir: Path, agent: str, model: str, complete, budget: int,
                    timeout: int, max_rollbacks: int, final_answer: bool, actions: Actions | None = None) -> dict:
    if (trial_dir / "result.json").exists():
        result = json.loads((trial_dir / "result.json").read_text())
        if not result["exception"]:
            return result
    if trial_dir.exists():
        shutil.rmtree(trial_dir)  # cut off mid-run or failed on the endpoint: start the trial over
    app = trial_dir / "app"
    shutil.copytree(task_dir / "environment", app)
    backend = LocalBackend(app, timeout)
    started, episode, exception = time.time(), None, None
    try:
        instruction = (task_dir / "instruction.md").read_text()
        if actions:
            instruction = task_text(instruction, "Reaction", budget)
        episode = await run_episode(instruction, complete, mode=MODES[agent], actions=actions,
                                    execute=backend.execute, submit=backend.submit, budget=budget,
                                    max_rollbacks=max_rollbacks, final_answer=final_answer)
        write_trajectory(trial_dir / "agent" / "trajectory.json",
                         trajectory(episode, agent_name=agent, model=model, session_id=trial_dir.name, budget=budget))
    except Exception as exc:  # recorded per trial; the job continues
        exception = f"{type(exc).__name__}: {exc}"
    # A verifier failure is a defect to fix, not an endpoint outage: record it, keep the job going, never rerun it.
    rewards, verifier_error = {}, None
    try:
        rewards = await verify(task_dir, app, trial_dir / "verifier")
    except RuntimeError as exc:
        verifier_error = str(exc)[-2000:]
    result = {"task_name": task_dir.name, "trial_name": trial_dir.name, "agent": agent, "model": model,
              "rewards": rewards, "exception": exception, "verifier_error": verifier_error,
              "seconds": round(time.time() - started, 1),
              "action_space": actions.mode if actions else None,
              "decisions": episode.decisions if episode and actions else None,
              "stop_reason": episode.stop_reason if episode else None,
              "n_calls": episode.n_calls if episode else None, "n_turns": len(episode.turns) if episode else None,
              "final_answer": episode.final_answer if episode else None,
              "rollbacks": dict(episode.rollbacks) if episode else None,
              "forced_closes": dict(episode.forced_closes) if episode else None,
              "tool_retries": episode.tool_retries if episode else None,
              "usage": episode.usage() if episode else None}
    (trial_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


async def run_job(args) -> None:
    job = args.jobs_dir / args.job_name
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in {"func", "resume", "allow_resume_override"}}
    actions = Actions.load(args.action_space, args.library, args.skill_count, args.macro_only)
    if actions:
        if args.agent != "umr-tools":
            raise ValueError("--action-space requires umr-tools")
        config.update(library_sha256=actions.digest(), final_answer=False)
    if MODES[args.agent] == "direct":
        config["direct_prompt_version"] = 2
    if job.exists():
        if not args.resume:
            raise SystemExit(f"{job} exists; job names are unique (instruction.md, Section 9); --resume continues it")
        # Concurrency, timeouts, the endpoint's address, the spelling of the jobs directory and the task selection may
        # change on resume: a job can move to another host or port with the same served model, and several clients
        # can share one job on disjoint task lists (never the same task at once). What shapes a trial must not.
        free = {"runner", "n_concurrent", "command_timeout", "base_url", "request_timeout", "jobs_dir",
                "task_ids", "task_ids_file", "limit"}
        saved = json.loads((job / "config.json").read_text())
        # Options added since the job started are absent from its config: they count as the behavior the job ran
        # with (LEGACY), or as None for options that only name inputs.
        changed = sorted(k for k in (set(saved) | set(config)) - free
                         if saved.get(k, LEGACY.get(k)) != config.get(k))
        if changed and (not args.allow_resume_override or actions or saved.get("action_space")):
            raise SystemExit(f"--resume needs the same arguments as the original run of {job}; differs: {changed}")
    else:
        job.mkdir(parents=True)
        (job / "config.json").write_text(json.dumps({"runner": "umr_gym.local", **config}, indent=2) + "\n")
    credentials = {"api_key": os.environ[args.api_key_name]} if args.api_key_name else {}
    complete = litellm_completer(args.model, api_base=args.base_url, credentials=credentials,
                                 temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens,
                                 keep_reasoning=True, extra_body=json.loads(args.extra_body) if args.extra_body else None,
                                 timeout=args.request_timeout, force_close_thinking=args.force_close_thinking,
                                 loop_detect=args.loop_detect)
    task_ids = args.task_ids or (args.task_ids_file.read_text().split() if args.task_ids_file else None)
    tasks = tasks_in(args.path, task_ids, args.limit)
    gate = asyncio.Semaphore(args.n_concurrent)

    async def one(task_dir: Path, attempt: int) -> dict:
        async with gate:
            return await run_trial(task_dir, job / f"{task_dir.name}__{attempt}", args.agent, args.model, complete,
                                   args.budget, args.command_timeout, args.max_rollbacks, args.final_answer, actions)

    results = await asyncio.gather(*(one(t, i) for t in tasks for i in range(args.n_attempts)))
    # Infrastructure failures (endpoint errors) are rerun, not scored as model failures.
    valid = [r for r in results if not r["exception"] and not r.get("verifier_error")]
    keys = sorted({k for r in valid for k in r["rewards"]})
    summary = {"n_trials": len(results), "n_valid": len(valid), "n_tasks": len(tasks), "n_attempts": args.n_attempts,
               "mean_over_valid": {k: round(sum(r["rewards"].get(k, 0) for r in valid) / len(valid), 4)
                                   for k in keys} if valid else {},
               "exceptions": [r["trial_name"] for r in results if r["exception"]],
               "verifier_errors": [r["trial_name"] for r in results if r.get("verifier_error")],
               "stop_reasons": dict(Counter(r["stop_reason"] for r in results)),
               "final_answers": dict(Counter(r.get("final_answer") for r in results)),
               "rollbacks": dict(sum((Counter(r.get("rollbacks") or {}) for r in results), Counter())),
               "forced_closes": dict(sum((Counter(r.get("forced_closes") or {}) for r in results), Counter())),
               "usage": {k: sum((r["usage"] or {}).get(k) or 0 for r in results)
                         for k in ("prompt_tokens", "completion_tokens", "cost_usd")}}
    (job / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


async def replay_trial(trial_dir: Path, timeout: int) -> dict:
    """Re-run every executed tool call of a Harbor trial locally; observations and reward must match."""
    config = json.loads((trial_dir / "config.json").read_text())
    harbor = json.loads((trial_dir / "result.json").read_text())
    task_dir = Path(config["task"]["path"])
    traj = json.loads((trial_dir / "agent" / "trajectory.json").read_text())
    actions = Actions(**traj["extra"]["actions"]) if (traj.get("extra") or {}).get("actions") else None
    compared, mismatches = 0, []
    with tempfile.TemporaryDirectory() as tmp:
        app = Path(tmp) / "app"
        shutil.copytree(task_dir / "environment", app)
        backend = LocalBackend(app, timeout)
        for step in traj["steps"]:
            results = {r["source_call_id"]: r["content"] for r in (step.get("observation") or {}).get("results", [])}
            for call in step.get("tool_calls") or []:
                recorded = results[call["tool_call_id"]]
                if call["function_name"] == "finish" or recorded.startswith(NOT_EXECUTED):
                    continue
                args = call["arguments"]
                if call["function_name"] == "submit_route":
                    local = await backend.submit([step_argv(s) for s in args["steps"]])
                else:
                    local = await backend.execute(command_argv(call["function_name"], args, actions))
                compared += 1
                if local != recorded:
                    mismatches.append({"step_id": step["step_id"], "call": call["function_name"],
                                       "harbor": recorded[:300], "local": local[:300]})
        rewards = await verify(task_dir, app, Path(tmp) / "verifier")
    harbor_rewards = (harbor.get("verifier_result") or {}).get("rewards") or {}
    return {"trial": trial_dir.name, "calls_compared": compared, "mismatches": mismatches,
            "reward_harbor": harbor_rewards.get("reward"), "reward_local": rewards["reward"],
            "rewards_equal": harbor_rewards == rewards}


async def replay_job(args) -> None:
    trials = sorted(p for p in args.job.iterdir() if (p / "agent" / "trajectory.json").exists())
    gate = asyncio.Semaphore(args.n_concurrent)

    async def one(trial_dir: Path) -> dict:
        async with gate:
            return await replay_trial(trial_dir, args.command_timeout)

    reports = await asyncio.gather(*map(one, trials))
    summary = {"job": str(args.job), "trials": len(reports),
               "calls_compared": sum(r["calls_compared"] for r in reports),
               "observation_mismatches": sum(len(r["mismatches"]) for r in reports),
               "reward_mismatches": [r["trial"] for r in reports if not r["rewards_equal"]]}
    (args.job / "parity.json").write_text(json.dumps({"summary": summary, "trials": reports}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if summary["observation_mismatches"] or summary["reward_mismatches"]:
        raise SystemExit(1)


async def oracle_task(task_dir: Path, timeout: int) -> dict:
    """Harbor's oracle without a sandbox: replay the `umr` lines of solution/solve.sh, then run the verifier."""
    with tempfile.TemporaryDirectory() as tmp:
        app = Path(tmp) / "app"
        shutil.copytree(task_dir / "environment", app)
        backend = LocalBackend(app, timeout)
        for line in (task_dir / "solution" / "solve.sh").read_text().splitlines():
            if line.startswith("umr "):
                await backend.execute(shlex.split(line)[1:])
        rewards = await verify(task_dir, app, Path(tmp) / "verifier")
    return {"task": task_dir.name, "reward": rewards["reward"]}


async def oracle_job(args) -> None:
    gate = asyncio.Semaphore(args.n_concurrent)

    async def one(task_dir: Path) -> dict:
        async with gate:
            return await oracle_task(task_dir, args.command_timeout)

    reports = await asyncio.gather(*map(one, tasks_in(args.path, None, None)))
    failed = [r for r in reports if r["reward"] != 1.0]
    print(json.dumps({"path": str(args.path), "tasks": len(reports), "reward_1": len(reports) - len(failed),
                      "failed": failed}, indent=2))
    if failed:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the UMR-Gym harnesses without a sandbox, or check parity.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run an agent on Harbor task directories with the local backend.")
    run.add_argument("-p", "--path", type=Path, required=True, help="Directory of Harbor tasks.")
    run.add_argument("-a", "--agent", choices=sorted(MODES), default="umr-tools")
    run.add_argument("--action-space", choices=["primitive", "batch", "skill", "recursive"])
    run.add_argument("--library", type=Path)
    run.add_argument("--skill-count", type=int)
    run.add_argument("--macro-only", action="store_true",
                     help="Expose only composite Skill calls for skill or recursive rollouts.")
    run.add_argument("-m", "--model", required=True, help="LiteLLM model name, e.g. openai/deepseek-v4.1-flash.")
    run.add_argument("--base-url", help="OpenAI-compatible endpoint.")
    run.add_argument("--api-key-name", help="Environment variable that holds the API key.")
    run.add_argument("--env-file", type=Path, help="Load variables from this file first.")
    run.add_argument("-k", "--n-attempts", type=int, default=1)
    run.add_argument("-n", "--n-concurrent", type=int, default=8)
    run.add_argument("-l", "--limit", type=int)
    run.add_argument("--task-ids", nargs="+")
    run.add_argument("--task-ids-file", type=Path, help="File with one task id per line.")
    run.add_argument("--budget", type=int, default=BUDGET, help="umr calls per episode")
    run.add_argument("--max-rollbacks", type=int, default=MAX_ROLLBACKS,
                     help="Consecutive re-samples of a response the harness cannot use; 0 answers it at once")
    run.add_argument("--final-answer", action=argparse.BooleanOptionalAction, default=True,
                     help="Ask for the complete route when the tool loop ends without finish")
    run.add_argument("--force-close-thinking", action=argparse.BooleanOptionalAction, default=False,
                     help="On thinking truncation or loop, close </think> via assistant prefill and generate a tool call")
    run.add_argument("--loop-detect", action=argparse.BooleanOptionalAction, default=False,
                     help="Stream reasoning and abort early when a degenerate repetition loop is detected")
    run.add_argument("--allow-resume-override", action="store_true",
                     help="Allow --resume when harness options (e.g. max_tokens, force_close_thinking) intentionally differ")
    run.add_argument("--temperature", type=float)
    run.add_argument("--top-p", type=float)
    run.add_argument("--max-tokens", type=int, default=32768, help="Per response, reasoning included.")
    run.add_argument("--extra-body", help='Provider options as JSON, e.g. \'{"top_k": 20, "reasoning": {"enabled": true}}\'.')
    run.add_argument("--command-timeout", type=int, default=300)
    run.add_argument("--request-timeout", type=float, default=REQUEST_TIMEOUT, help="Seconds for one model response")
    run.add_argument("-o", "--jobs-dir", type=Path, default=REPO / "jobs")
    run.add_argument("--job-name", required=True, help="<yyyymmdd>_<dataset>_<agent>-<model>_local_k<attempts>")
    run.add_argument("--resume", action="store_true", help="Continue an interrupted job; finished trials are kept.")
    run.set_defaults(func=run_job)
    replay = commands.add_parser("replay", help="Replay a Harbor job's tool calls locally and compare.")
    replay.add_argument("job", type=Path, help="Harbor job directory.")
    replay.add_argument("-n", "--n-concurrent", type=int, default=16)
    replay.add_argument("--command-timeout", type=int, default=300)
    replay.set_defaults(func=replay_job)
    oracle = commands.add_parser("oracle", help="Replay every task's reference solution and require reward 1.0.")
    oracle.add_argument("-p", "--path", type=Path, required=True, help="Directory of Harbor tasks.")
    oracle.add_argument("-n", "--n-concurrent", type=int, default=16)
    oracle.add_argument("--command-timeout", type=int, default=300)
    oracle.set_defaults(func=oracle_job)
    args = parser.parse_args()
    if getattr(args, "env_file", None):
        load_dotenv(args.env_file)
    asyncio.run(args.func(args))


if __name__ == "__main__":
    main()
