## UMR-Gym → Harbor Adapter

Private adapter. UMR-Gym tasks contain ABSynth-derived data and must not be published to the Harbor registry
or any public repository until the ABSynth release terms are confirmed.

## Overview

UMR-Gym is a known-product mechanism reconstruction task. The agent gets the recorded reactants, conditions
and product of a reaction, plus the executor's starting inventory with numbered atoms. It must find the
elementary steps between them with the `umr` command, which runs the UMR executor and checks every step.
The tasks come from the ABSynth-UMR bundle after the cleaning pipeline in `src/mechprover/data/clean.py`.
`outputs/clean/v1/README.md` gives the counts and splits: 7,416 paths, split into `train` 4,475, `dev` 196,
`train_extra` 2,274, `val_id` 188 and `test_id` 283.

## Generated task structure

```
datasets/umr-gym/<task_id>/
  task.toml               separate verifier; artifact /app/route.json
  instruction.md          reaction, starting inventory, phases, umr manual, budget, scoring
  environment/Dockerfile  FROM umr-gym-base:<version>; COPY task.json
  environment/task.json   start document and product only
  solution/solve.sh       reference steps as umr step commands
  tests/test.sh           python -m mechprover.env.verifier
  tests/reference.json    reference intermediates (verifier container only)
```

`/logs/verifier/reward.json` carries `reward` (1 for a full solve, else a quarter of each of: executing to
the product, and the fraction of reference intermediates matched in order), together with
`executes_to_product`, `matches_reference`, the individual checks and the reporting variants.

## Usage

```bash
# from the repository root: build the shared image once
DEBIAN_MIRROR=https://mirrors.tuna.tsinghua.edu.cn bash scripts/ops/build_image.sh

# generate tasks from the P1 task table
cd adapters/umr-gym
uv run python -m umr_gym.main --splits train --limit 50 --seed 0 --network-mode public \
  --output-dir ../../datasets/umr-gym-pilot

# validate with the oracle and the no-op agent
cd ../..
harbor run -p datasets/umr-gym-pilot -a oracle -e docker -n 8 -k 5 -o jobs --job-name pilot-oracle-k5
harbor run -p datasets/umr-gym-pilot -a nop -e docker -n 8 -o jobs --job-name pilot-nop
```

Flags beyond the required `--output-dir`, `--limit`, `--overwrite` and `--task-ids`:

- `--tasks-file`: default `outputs/clean/v1/tasks.jsonl.gz`.
- `--splits`
- `--image`
- `--budget`: default 32 calls.
- `--network-mode`: default `no-network`. Harbor 0.27's Docker backend rejects `no-network`, so use `public` there.
- `--seed`: shuffle before `--limit`.

## Notes

- Parity experiments do not apply: UMR-Gym has no original harness to match. `parity_experiment.json` and
  `adapter_metadata.json` are the unfilled scaffold files.
- On E2B, each task's distinct `environment/` becomes its own template build. See instruction.md
  Section 6.3 before large E2B runs.
