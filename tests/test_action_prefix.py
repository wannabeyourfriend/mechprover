import json
from copy import deepcopy
from pathlib import Path

import pytest

from mechprover.env import tool
from mechprover.env.verifier import score
from mechprover.train.action_prefix import ARMS, augment, bond_changes, encode, explain
from mechprover.train.oracle_replay import verify_trajectory
from mechprover.train.prefix_teacher import action_prefix, check_note, request_body, teacher_messages
from mechprover.train.umr_examples import examples
from umr_gym.actions import Actions
from umr_gym.harness import command_argv


@pytest.fixture(scope="module")
def public():
    return examples(Path(__file__).resolve().parents[1] / "vendor/UMR-Language")


def test_public_arms_and_supervision(public):
    rows, keys, flat, nested, notes = public
    assert len(flat) == 16
    task, source = rows[0]
    assert task["task_id"] == "umr-toc-173"
    shared = explain(task, source, source, {}, None, notes)
    for arm in ARMS:
        record, menu = encode(task, source, arm, keys, flat, nested)
        n = {"primitive": 4, "skill": 2, "batch": 2, "matched_batch": 2, "recursive": 1}[arm]
        assert len(record["messages"]) == n * 2 + 4
        trace = explain(task, source, record, menu, None, notes)
        assert len(trace) == 4
        for reuse in (True, False):
            for prefix in (True, False):
                result = augment(task, record, menu, shared if reuse else trace, reuse, prefix, "umr")
                msgs = result["messages"]
                assert msgs[:2] == record["messages"][:2]
                assert msgs[3::2] == record["messages"][3::2]
                for msg in msgs[2:-2:2]:
                    fn = msg["tool_calls"][0]["function"]
                    assert msg["reasoning_content"].startswith(action_prefix(fn)) == prefix
                assert msgs[-2:] == source["messages"][-2:]
        assert record["messages"][-3] == source["messages"][-3]
        with pytest.raises(ValueError, match="Missing or extra"):
            augment(task, record, menu, trace[:-1], False, True, "umr")


def test_prefill_scope(public):
    rows, _, _, _, _ = public
    task, source = rows[0]
    fn = source["messages"][2]["tool_calls"][0]["function"]
    changes = bond_changes(task)
    assert changes[0]["N1-C4"] == [0, 1] and changes[3]["N1-C4"] == [1, 2]
    messages = teacher_messages(task, task["initial_state"], fn, fn["arguments"], 0, 1, changes[0])
    for backend in ("openrouter", "vllm"):
        body = request_body(messages, backend, "qwen4-35b-a3b", 512)
        assert "ACCEPTED as step" not in json.dumps(body)
        assert task["task_id"] not in json.dumps(body)
        if backend == "vllm":
            assert body["prompt"].endswith("<think>" + action_prefix(fn))
        else:
            assert body["messages"][-1] == {"role": "assistant", "content": action_prefix(fn)}
    for text in ("", "<think>", "<|im_end|>", "<tool_call>", "Action: " + json.dumps(fn)):
        with pytest.raises(ValueError):
            check_note(text)


def test_recursive_atomic_commit(public, tmp_path, monkeypatch):
    rows, keys, flat, nested, _ = public
    task, source = rows[0]
    record, menu = encode(task, source, "recursive", keys, flat, nested)
    fn = record["messages"][2]["tool_calls"][0]["function"]
    actions = Actions("recursive", menu)
    cmd, raw = command_argv(fn["name"], fn["arguments"], actions)
    assert cmd == "sequence" and json.loads(raw) == task["oracle"]
    monkeypatch.setenv("UMR_WORKDIR", str(tmp_path))
    (tmp_path / "task.json").write_text(json.dumps(task))
    route = tmp_path / "route.json"
    invalid = task["oracle"][:3] + [task["oracle"][1]]
    assert tool.main([cmd, json.dumps(invalid)]) == 1 and not route.exists()
    assert tool.main([cmd, raw]) == 0
    assert score(task, route)[0]["matches_reference"] == 1
    cycle = deepcopy(menu)
    parent = fn["arguments"]["id"]
    cycle[parent]["body"][0]["call"] = parent
    with pytest.raises(ValueError, match="cycle"):
        Actions("recursive", cycle).expand("umr_macro", fn["arguments"])


def test_mismatched_routes_are_rejected(public):
    rows, keys, flat, nested, _ = public
    task, source = rows[0]
    record, menu = encode(task, source, "skill", keys, flat, nested)
    with pytest.raises(ValueError, match="training records"):
        verify_trajectory(record, {**task, "split": "test_id"}, menu)
    for index in (0, 3):
        bad = deepcopy(record)
        bad["messages"][index]["content"] = source["messages"][1]["content"]
        with pytest.raises(ValueError):
            verify_trajectory(bad, task, menu)
    bad = deepcopy(record)
    bad["messages"][2]["tool_calls"][0]["function"]["arguments"]["atoms"].reverse()
    with pytest.raises(ValueError, match="oracle mismatch"):
        verify_trajectory(bad, task, menu)
