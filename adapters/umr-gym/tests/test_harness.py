import asyncio
import gzip
import json

from harbor.utils.trajectory_validator import TrajectoryValidator

from umr_gym.adapter import DEFAULT_TASKS
from umr_gym.agent import trajectory
from umr_gym.harness import Completion, ToolCall, run_episode, step_argv, step_arguments
from umr_gym.local import LocalBackend, verify


class Script:
    """A fixed policy that drives the real harness loop: one Completion per model turn, in order."""

    def __init__(self, turns: list[list[tuple[str, dict]]]):
        self.turns = iter(turns)
        self.n = 0

    async def __call__(self, messages, tools) -> Completion:
        calls = []
        for name, arguments in next(self.turns):
            self.n += 1
            calls.append(ToolCall(f"call-{self.n}", name, json.dumps(arguments)))
        return Completion(content="", tool_calls=calls, usage={"prompt_tokens": 1, "completion_tokens": 1})


def play(task_dir, tmp_path, script, mode, budget=32):
    app = tmp_path / "app"
    app.mkdir(parents=True)
    for f in (task_dir / "environment").iterdir():
        (app / f.name).write_bytes(f.read_bytes())
    backend = LocalBackend(app, timeout=300)

    async def go():
        episode = await run_episode((task_dir / "instruction.md").read_text(), script, mode=mode,
                                    execute=backend.execute, submit=backend.submit, budget=budget)
        return episode, await verify(task_dir, app, tmp_path / "verifier")

    return asyncio.run(go())


def test_tool_arguments_round_trip_every_oracle_step():
    with gzip.open(DEFAULT_TASKS, "rt") as handle:
        oracle_steps = [argv for row in map(json.loads, handle) for argv in row["oracle"]]
    assert len(oracle_steps) > 20_000
    for argv in oracle_steps:
        assert step_argv(step_arguments(argv)) == argv


def test_umr_harness_reaches_full_reward_on_reference_routes(rows, task_dirs, tmp_path):
    for row in rows:
        steps = [[("umr_step", step_arguments(argv))] for argv in row["oracle"]]
        script = Script(steps + [[("umr_show", {}), ("finish", {})]])
        episode, rewards = play(task_dirs[row["task_id"]], tmp_path / row["task_id"], script, "umr")
        assert episode.stop_reason == "finish"
        assert episode.n_calls == len(row["oracle"]) + 1
        assert all(text.startswith("ACCEPTED") for turn in episode.turns[:-1] for _, _, text in turn.calls)
        assert rewards["reward"] == 1.0, (row["task_id"], rewards)
        assert TrajectoryValidator().validate(trajectory(episode, agent_name="umr-tools", model="script")
                                              .to_json_dict())


def test_direct_harness_submission_is_replayed_by_the_verifier(rows, task_dirs, tmp_path):
    for row in rows:
        script = Script([[("submit_route", {"steps": [step_arguments(a) for a in row["oracle"]]})]])
        episode, rewards = play(task_dirs[row["task_id"]], tmp_path / row["task_id"], script, "direct")
        assert episode.stop_reason == "submitted"
        assert episode.turns[0].calls[0][2] == f"Saved {len(row['oracle'])} steps."
        assert rewards["reward"] == 1.0, (row["task_id"], rewards)


def test_invalid_calls_and_budget_end_the_episode(rows, task_dirs, tmp_path):
    row = rows[0]
    # Malformed umr_* calls count against the budget, so a model cannot loop on them.
    script = Script([[("umr_step", {"moves": "PAIR(1,2)", "colour": "red"})],
                     [("umr_teleport", {})],
                     [("umr_show", {}), ("umr_show", {})]])
    episode, rewards = play(task_dirs[row["task_id"]], tmp_path, script, "umr", budget=3)
    texts = [text for turn in episode.turns for _, _, text in turn.calls]
    assert texts[0] == "Invalid call to umr_step: unknown argument(s) colour"
    assert texts[1] == "Invalid call to umr_teleport: unknown tool umr_teleport"
    assert texts[2].startswith("Current state after 0 accepted step(s)")
    assert texts[3] == "Not run: the budget of 3 umr calls is used up."
    assert episode.stop_reason == "budget" and episode.n_calls == 3
    assert rewards["reward"] == 0.0
