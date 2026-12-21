import asyncio
import gzip
import json

from harbor.utils.trajectory_validator import TrajectoryValidator

from umr_gym.adapter import DEFAULT_TASKS
from umr_gym.agent import trajectory
from umr_gym.harness import (DIRECT_TOOLS, FINAL_ANSWER_RETRIES, KEEP_TOOL_RESULTS, OMITTED, TOOL_RETRIES, Completion,
                             ContextExceeded, ToolCall, ToolUnavailable, run_episode, step_argv, step_arguments)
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


def play(task_dir, tmp_path, script, mode, budget=32, execute=None, **options):
    app = tmp_path / "app"
    app.mkdir(parents=True)
    for f in (task_dir / "environment").iterdir():
        (app / f.name).write_bytes(f.read_bytes())
    backend = LocalBackend(app, timeout=300)

    async def go():
        episode = await run_episode((task_dir / "instruction.md").read_text(), script, mode=mode,
                                    execute=execute(backend) if execute else backend.execute,
                                    submit=backend.submit, budget=budget, **options)
        return episode, await verify(task_dir, app, tmp_path / "verifier")

    return asyncio.run(go())


def observations(episode):
    return [text for turn in episode.turns for _, _, text in turn.calls]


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
        assert episode.messages[1]["content"] == (task_dirs[row["task_id"]] / "instruction.md").read_text()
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
        system, user = (m["content"] for m in episode.messages[:2])
        assert "submit_route" in system and "submit_route" in user
        assert "once" in user and "`steps` array" in user
        for text in ("umr", "terminal", "ACCEPTED", "REJECTED", "/app/route.json", "--phase", "calls"):
            assert text not in user
        for text in (row["source"]["name"], row["source"]["recorded_reactants_smiles"],
                     row["source"]["conditions"], row["product_smiles"], row["initial_state"],
                     "PAIR(a,b)", "SPLIT(a,b->t)", "SHIFT(a,b,c)", "FISHHOOK", "The grader replays"):
            assert text in user
        for phase in row["start"].get("phases") or []:
            assert phase["phase_id"] in user
            assert "`phase` field" in user
        assert episode.stop_reason == "submitted"
        assert episode.turns[0].calls[0][2] == f"Saved {len(row['oracle'])} steps."
        assert rewards["reward"] == 1.0, (row["task_id"], rewards)


def test_invalid_calls_and_budget_end_the_episode_without_healing(rows, task_dirs, tmp_path):
    row = rows[0]
    # The teacher-rollout harness: malformed umr_* calls are answered and count against the budget.
    script = Script([[("umr_step", {"moves": "PAIR(1,2)", "colour": "red"})],
                     [("umr_teleport", {})],
                     [("umr_show", {}), ("umr_show", {})]])
    episode, rewards = play(task_dirs[row["task_id"]], tmp_path, script, "umr", budget=3,
                            max_rollbacks=0, final_answer=False)
    texts = observations(episode)
    assert texts[0] == "Invalid call to umr_step: unknown argument(s) colour"
    assert texts[1] == "Invalid call to umr_teleport: unknown tool umr_teleport"
    assert texts[2].startswith("Current state after 0 accepted step(s)")
    assert texts[3] == "Not run: the budget of 3 umr calls is used up."
    assert episode.stop_reason == "budget" and episode.n_calls == 3 and episode.final_answer is None
    assert rewards["reward"] == 0.0


def test_unusable_responses_are_resampled(rows, task_dirs, tmp_path):
    row = rows[0]
    rejected = {"moves": "PAIR(1,2)", "type": "SN2"}
    script = Script([[],  # no tool call
                     [("umr_step", {"moves": "PAIR(1,2)", "colour": "red"})],  # cannot run
                     [("umr_step", rejected)],
                     [("umr_step", rejected)],  # the same step on the unchanged state
                     [("umr_step", step_arguments(row["oracle"][0]))],
                     [("umr_step", rejected), ("finish", {})]])  # allowed again once the state changed
    episode, _ = play(task_dirs[row["task_id"]], tmp_path, script, "umr")
    assert episode.rollbacks == {"no_tool_call": 1, "invalid_call": 1, "repeated_rejected_step": 1}
    texts = observations(episode)
    assert [t.split()[0] for t in texts] == ["REJECTED:", "ACCEPTED", "REJECTED:", "Episode"]
    assert episode.stop_reason == "finish" and episode.final_answer is None and episode.n_calls == 3
    assert len(episode.discarded) == 3 and len(episode.turns) == 3


def test_final_answer_after_the_budget(rows, task_dirs, tmp_path):
    row = rows[0]
    route = [step_arguments(argv) for argv in row["oracle"]]
    script = Script([[("umr_show", {})], [("umr_route", {})],
                     [("umr_show", {})],  # the final turn offers only submit_route: asked again
                     [("submit_route", {"steps": route})]])
    episode, rewards = play(task_dirs[row["task_id"]], tmp_path, script, "umr", budget=2)
    assert episode.stop_reason == "budget" and episode.final_answer == "submitted"
    assert episode.rollbacks == {"final_answer": 1}
    assert episode.turns[-1].prompt.startswith("You have used all 2 umr calls. No more umr calls will run.")
    assert observations(episode)[-1] == f"Saved {len(route)} steps."
    assert rewards["reward"] == 1.0, rewards
    assert TrajectoryValidator().validate(trajectory(episode, agent_name="umr-tools", model="script").to_json_dict())


def test_failed_final_answer_keeps_the_accepted_steps(rows, task_dirs, tmp_path):
    row = rows[0]
    steps = [[("umr_step", step_arguments(argv))] for argv in row["oracle"]]
    script = Script(steps + [[]] * FINAL_ANSWER_RETRIES)
    episode, rewards = play(task_dirs[row["task_id"]], tmp_path, script, "umr", budget=len(steps))
    assert episode.stop_reason == "budget" and episode.final_answer == "failed"
    assert rewards["reward"] == 1.0, rewards


def test_context_overflow_compacts_the_history_for_the_final_answer(rows, task_dirs, tmp_path):
    row = rows[0]
    route = [step_arguments(argv) for argv in row["oracle"]]
    script = Script([[("umr_show", {})]] * 7 + [[("submit_route", {"steps": route})]])
    seen, n = [], 0

    async def complete(messages, tools):
        nonlocal n
        n += 1
        if n == 8:
            raise ContextExceeded("full")
        if tools == DIRECT_TOOLS:
            seen.append(messages)
        return await script(messages, tools)

    episode, rewards = play(task_dirs[row["task_id"]], tmp_path, complete, "umr")
    assert episode.stop_reason == "context" and episode.final_answer == "submitted"
    tool_results = [m["content"] for m in seen[0] if m["role"] == "tool"]
    assert tool_results.count(OMITTED) == 7 - KEEP_TOOL_RESULTS
    assert seen[0][-1]["content"].startswith("The conversation has reached the model's context limit.")
    assert rewards["reward"] == 1.0, rewards


def test_tool_failures_are_retried(rows, task_dirs, tmp_path, monkeypatch):
    async def no_wait(_):
        pass

    monkeypatch.setattr("umr_gym.harness.asyncio.sleep", no_wait)
    row = rows[0]
    failures = iter([True, True, False, True, True, True])

    def flaky(backend):
        async def execute(argv):
            if next(failures):
                raise ToolUnavailable("Command timed out after 300 s.")
            return await backend.execute(argv)
        return execute

    script = Script([[("umr_show", {})], [("umr_show", {}), ("finish", {})]])
    episode, _ = play(task_dirs[row["task_id"]], tmp_path, script, "umr", execute=flaky)
    texts = observations(episode)
    assert texts[0].startswith("Current state after 0 accepted step(s)")
    assert texts[1] == f"Tool error: `umr show` failed to run {TOOL_RETRIES} times: Command timed out after 300 s."
    assert episode.tool_retries == 5


def test_detect_repetition_loop_and_forced_close_avoids_rollback(rows, task_dirs, tmp_path):
    from umr_gym.agent import detect_repetition_loop

    normal = " ".join(f"Step {i}: consider nucleophilic attack of atom {i} on carbonyl C{i+10}." for i in range(40))
    assert detect_repetition_loop(normal) is None

    unit = "Wait, let me re-verify the formal charge on oxygen atom 14 and check proton transfer again. "
    looping = "Initial thought about the substrate. " * 15 + unit * 6
    cutoff = detect_repetition_loop(looping)
    assert cutoff is not None and cutoff < len(looping)
    assert looping[:cutoff].count(unit) <= 1

    # Forced-close turn that still truncates should not burn max_rollbacks; forced_closes is recorded.
    row = rows[0]
    completions = iter([
        Completion(content="", tool_calls=[], reasoning="long reasoning...", finish_reason="length",
                   forced_close="length", usage={"prompt_tokens": 10, "completion_tokens": 100}),
        Completion(content="", tool_calls=[ToolCall("c1", "finish", "{}")], reasoning="done",
                   finish_reason="tool_calls", forced_close="loop_detected",
                   usage={"prompt_tokens": 10, "completion_tokens": 10}),
    ])

    async def complete(messages, tools):
        return next(completions)

    episode, _ = play(task_dirs[row["task_id"]], tmp_path, complete, "umr")
    assert episode.rollbacks == {}
    assert episode.forced_closes == {"length": 1, "loop_detected": 1}
    assert episode.stop_reason == "finish"
