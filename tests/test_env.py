import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mechprover.data.tasks import build
from mechprover.env import tool, verifier
from mechprover.env.executor import Session, contains, product_species, species

BIN = Path(sys.executable).parent


def setup_task(material, workdir, monkeypatch):
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "task.json").write_text(json.dumps(material.task))
    monkeypatch.setenv("UMR_WORKDIR", str(workdir))
    return workdir


def score(material, workdir):
    return verifier.score(json.loads(json.dumps(material.reference)), workdir / "route.json")[0]


def run_oracle(material):
    for step in material.steps:
        assert tool.main(["step", *tool.step_argv(step)]) == 0


def test_oracle_through_cli_scores_one(sample_records, tmp_path, monkeypatch):
    for record in sample_records:
        material = build(record)
        workdir = setup_task(material, tmp_path / material.task_id, monkeypatch)
        run_oracle(material)
        metrics = score(material, workdir)
        assert metrics["reward"] == 1.0, (material.task_id, metrics)
        assert metrics["matches_reference"] == 1.0 and metrics["no_repeat"] == 1.0
        assert metrics["binary"] == 1.0 and metrics["offset"] == 1.5


def test_no_route_scores_zero(sample_records, tmp_path, monkeypatch):
    for record in sample_records:
        material = build(record)
        workdir = setup_task(material, tmp_path / material.task_id, monkeypatch)
        metrics = score(material, workdir)
        assert metrics["reward"] == 0.0 and metrics["executes_to_product"] == 0.0, material.task_id


def product_before_last_step(material) -> bool:
    views = Session(material.task["start"], material.steps).views()
    product = material.task["product_smiles"]
    return contains(species(views[-2], False), product_species(product, False))


def test_partial_route_gets_partial_credit(sample_records, tmp_path, monkeypatch):
    material = next(m for m in map(build, sample_records)
                    if len(m.steps) >= 3 and not product_before_last_step(m))
    workdir = setup_task(material, tmp_path / material.task_id, monkeypatch)
    for step in material.steps[:-1]:
        assert tool.main(["step", *tool.step_argv(step)]) == 0
    metrics, report = verifier.score(material.reference, workdir / "route.json")
    k = len(material.steps) - 1
    assert metrics["executes_to_product"] == 0.0
    assert metrics["matched_fraction"] == 1.0
    assert metrics["reward"] == pytest.approx(0.25)
    assert metrics["ratio"] == pytest.approx(k / (k + 2 + report["stereo_required"]))


def test_rejected_step_keeps_state_and_undo(sample_records, tmp_path, monkeypatch, capsys):
    material = build(sample_records[-1])
    workdir = setup_task(material, tmp_path / material.task_id, monkeypatch)
    first = material.steps[0]
    assert tool.main(["step", *tool.step_argv(first)]) == 0
    before = (workdir / "route.json").read_text()
    assert tool.main(["step", "PAIR(1,1)"]) == 1
    assert "REJECTED" in capsys.readouterr().out
    assert (workdir / "route.json").read_text() == before
    assert tool.main(["step", "not a move"]) == 1
    assert tool.main(["undo"]) == 0
    assert json.loads((workdir / "route.json").read_text())["steps"] == []
    assert tool.main(["undo"]) == 1


def test_tampered_route_scores_zero(sample_records, tmp_path, monkeypatch):
    material = build(sample_records[0])
    workdir = setup_task(material, tmp_path / material.task_id, monkeypatch)
    run_oracle(material)
    route = json.loads((workdir / "route.json").read_text())
    route["steps"][0]["execution_mode"] = "net_transformation"
    (workdir / "route.json").write_text(json.dumps(route))
    metrics = score(material, workdir)
    assert metrics["replay_ok"] == 0.0 and metrics["reward"] == 0.0
    (workdir / "route.json").write_text("{not json")
    assert score(material, workdir)["reward"] == 0.0


def test_verifier_is_deterministic(sample_records, tmp_path, monkeypatch):
    material = build(sample_records[1])
    workdir = setup_task(material, tmp_path / material.task_id, monkeypatch)
    run_oracle(material)
    assert score(material, workdir) == score(material, workdir)


def test_reference_not_in_agent_files(sample_records):
    for record in sample_records:
        material = build(record)
        visible = json.dumps(material.task)
        assert '"events": []' in visible
        for key in material.reference["intermediates"]:
            assert json.dumps(key) not in visible


def test_console_script_and_verifier_cli(sample_records, tmp_path):
    material = build(sample_records[2])
    workdir = tmp_path / "cli"
    workdir.mkdir()
    (workdir / "task.json").write_text(json.dumps(material.task))
    (workdir / "reference.json").write_text(json.dumps(material.reference))
    env = {**os.environ, "UMR_WORKDIR": str(workdir)}
    for step in material.steps:
        done = subprocess.run([BIN / "umr", "step", *tool.step_argv(step)], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr
    shown = subprocess.run([BIN / "umr", "show"], env=env, capture_output=True, text=True).stdout
    assert "Recorded product: present" in shown
    subprocess.run([sys.executable, "-m", "mechprover.env.verifier", "--reference", str(workdir / "reference.json"),
                    "--route", str(workdir / "route.json"), "--out", str(workdir / "logs")], check=True,
                   capture_output=True)
    assert json.loads((workdir / "logs" / "reward.json").read_text())["reward"] == 1.0
