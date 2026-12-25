import asyncio
import json
import shutil

import pytest

from umr_gym.actions import Actions
from umr_gym.harness import command_argv, step_arguments
from umr_gym.local import LocalBackend, verify


def test_batch_atomic_and_verifiable(rows, task_dirs, tmp_path):
    row = next(r for r in rows if len(r["oracle"]) > 1)
    task = task_dirs[row["task_id"]]
    app = tmp_path/"app"
    shutil.copytree(task/"environment", app)
    backend = LocalBackend(app,300)
    steps = [step_arguments(s) for s in row["oracle"]]
    batch = Actions.load("batch")
    commands = command_argv("umr_batch",{"steps":steps[:2]},batch)
    # Repeating a real step consumes the same electron pair twice; the second step fails and the state must not change.
    bad = command_argv("umr_batch",{"steps":[steps[0],steps[0]]},batch)
    assert asyncio.run(backend.execute(bad)).startswith("REJECTED")
    assert json.loads((app/"route.json").read_text())["steps"] == []
    assert asyncio.run(backend.execute(commands)).startswith("ACCEPTED as step 2.")
    for step in steps[2:]:
        assert asyncio.run(backend.execute(command_argv("umr_step",step))).startswith("ACCEPTED")
    assert asyncio.run(verify(task,app,tmp_path/"verifier"))["reward"]==1
    with pytest.raises(ValueError):
        command_argv("umr_batch",{"steps":steps[:1]},batch)


def test_macro_real_route(tmp_path):
    from umr_gym.adapter import REPO

    import gzip
    with gzip.open(REPO/"outputs/clean/v1/tasks.jsonl.gz") as f:
        row=next(r for r in map(json.loads,f) if r["task_id"]=="absynth-11114-a055fff50c43")
    template=[{"moves":"PAIR($1,$2); SPLIT($2,$3->$3)"},{"moves":"PAIR($3,$2); SPLIT($2,$4->$4)"}]
    actions=Actions("skill",{"M01":{"steps":template,"arity":4}})
    values={"id":"M01","atoms":[30,18,19,20]}
    cmd=command_argv("umr_macro",values,actions)
    assert json.loads(cmd[1])==row["oracle"][:2]
    for args in [dict(values,id="none"),dict(values,atoms=[30,18,19,19]),dict(values,atoms=[30,18])]:
        with pytest.raises(ValueError):
            command_argv("umr_macro",args,actions)
    with pytest.raises(ValueError):
        command_argv("umr_macro",values,Actions.load("primitive"))
    from umr_gym.adapter import UMRGymAdapter
    task=UMRGymAdapter(tmp_path/"tasks").write_task(row)
    app=tmp_path/"app"
    shutil.copytree(task/"environment",app)
    backend=LocalBackend(app,300)
    assert asyncio.run(backend.execute(cmd)).startswith("ACCEPTED as step 2.")
    for step in row["oracle"][2:]:
        assert asyncio.run(backend.execute(["step",*step])).startswith("ACCEPTED")
    assert asyncio.run(verify(task,app,tmp_path/"verifier"))["reward"]==1
