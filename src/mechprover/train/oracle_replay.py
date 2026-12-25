from mechprover.env.executor import Session, Step
from mechprover.env.tool import describe, parse_step
from mechprover.env.verifier import score_steps
from umr_gym.actions import Actions
from umr_gym.harness import action_tools, observation, step_argv


def verify_trajectory(record: dict, task: dict, library: dict) -> None:
    """Replay an oracle SFT conversation and check each action, observation and final score."""
    key = task["task_id"]
    if record.get("task_id") != key or task["split"] != "train" or record.get("split") != "train":
        raise ValueError(f"{key}: expected matching training records")
    mode = record.get("action_space")
    if mode == "matched_batch":
        mode = "batch"
    needs_library = mode in ("skill", "recursive")
    if (not needs_library and mode not in ("primitive", "batch")) or (needs_library and not library):
        raise ValueError(f"{key}: invalid action space or missing library")
    actions = Actions(mode, library if needs_library else {})
    messages = record["messages"]
    if len(messages) < 6 or len(messages) % 2 or [m.get("role") for m in messages[:2]] != ["system", "user"]:
        raise ValueError(f"{key}: expected a task followed by action and observation pairs")
    if record.get("tools") != action_tools(actions) or messages[0]["content"] != actions.system(128):
        raise ValueError(f"{key}: inconsistent tools or skill IDs")
    user = messages[1]["content"]
    product = task["product_smiles"]
    if task["initial_state"] not in user or f"- Recorded product: `{product}`" not in user:
        raise ValueError(f"{key}: inconsistent initial inventory or target")

    session = Session(task["start"])
    seen = set()
    for i in range(2, len(messages), 2):
        assistant, tool = messages[i:i + 2]
        calls = assistant.get("tool_calls")
        if (assistant.get("role") != "assistant" or not isinstance(calls, list) or len(calls) != 1
                or tool.get("role") != "tool"):
            raise ValueError(f"{key}: invalid assistant/tool pair at message {i}")
        call = calls[0]
        call_id = call.get("id")
        if (call.get("type") != "function" or not isinstance(call_id, str) or not call_id
                or call_id in seen or tool.get("tool_call_id") != call_id):
            raise ValueError(f"{key}: invalid tool linkage at message {i}")
        seen.add(call_id)
        fn = call["function"]
        name, args = fn["name"], fn["arguments"]
        if not isinstance(args, dict):
            raise ValueError(f"{key}: expected structured arguments at message {i}")
        if i == len(messages) - 2:
            if name != "finish" or args or tool.get("content") != "Episode finished.":
                raise ValueError(f"{key}: invalid final call or observation")
            break

        # Every step inside a macro is compared with the original route; tool feedback is checked at decision boundaries.
        expanded = [args] if name == "umr_step" else actions.expand(name, args)
        for raw in expanded:
            n = len(session.steps)
            step = parse_step(step_argv(raw))
            if n >= len(task["steps"]) or step != Step.model_validate(task["steps"][n]):
                raise ValueError(f"{key}: oracle mismatch at step {n + 1}")
            accepted, reason = session.try_step(step)
            if not accepted:
                raise ValueError(f"{key}: rejected step {n + 1}: {reason}")
        expected = observation(f"ACCEPTED as step {len(session.steps)}.\n{describe(session, product)}")
        if tool.get("content") != expected:
            raise ValueError(f"{key}: tool observation mismatch at message {i + 1}")

    if len(session.steps) != len(task["steps"]):
        raise ValueError(f"{key}: incomplete oracle route")
    metrics, report = score_steps(task, session.steps)
    if metrics["matches_reference"] != 1.0:
        raise ValueError(f"{key}: failed final verifier: {report}")
