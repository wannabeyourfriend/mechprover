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
  task.toml               separate verifier; artifact /app/route.json;
                          docker_image = "umr-gym-base:<version>", workdir = "/app"
  instruction.md          reaction, starting inventory, phases, umr manual, budget, scoring
  environment/task.json   start document and product only (uploaded to /app at start)
  environment/route.json  {"steps": []}
  solution/solve.sh       reference steps as umr step commands
  tests/test.sh           python -m mechprover.env.verifier
  tests/reference.json    reference intermediates (verifier container only)
```

`/logs/verifier/reward.json` carries `reward` (1 for a full solve, else a quarter of each of: executing to
the product, and the fraction of reference intermediates matched in order), together with
`executes_to_product`, `matches_reference`, the individual checks and the reporting variants.

## Usage

`harbor` below is the Harbor 0.28.0 pinned in this package (`uv sync`), not a global install. Job names
follow `<yyyymmdd>_<dataset>_<agent>[-<model>]_<env>_k<attempts>[_<tag>]` (instruction.md, Section 9).

```bash
# from the repository root: build the shared image once (Docker backend)
DEBIAN_MIRROR=https://mirrors.tuna.tsinghua.edu.cn bash scripts/ops/build_image.sh

# generate tasks from the P1 task table
cd adapters/umr-gym && uv sync
uv run python -m umr_gym.main --splits train --limit 50 --seed 0 --output-dir ../../datasets/umr-gym-pilot

# validate with the oracle and the no-op agent (Docker; for E2B see below)
uv run harbor run -p ../../datasets/umr-gym-pilot -a oracle -k 5 -n 8 -e docker -o ../../jobs \
  --job-name 20261207_umr-gym-pilot_oracle_docker_k5
uv run harbor run -p ../../datasets/umr-gym-pilot -a nop -k 1 -n 8 -e docker -o ../../jobs \
  --job-name 20261207_umr-gym-pilot_nop_docker_k1
```

Flags beyond the required `--output-dir`, `--limit`, `--overwrite` and `--task-ids`:

- `--tasks-file`: default `outputs/clean/v1/tasks.jsonl.gz`.
- `--splits`
- `--image`
- `--budget`: default 32 calls.
- `--network-mode`: default `no-network`. Harbor 0.28 enforces it on Docker and E2B; the global Harbor 0.27
  tool rejects it on Docker.
- `--seed`: shuffle before `--limit`.

## Agents and harnesses

The tasks are agent-agnostic: `instruction.md` documents the `umr` command, so any Harbor agent with a
shell (Terminus-2, mini-swe-agent, Codex) can run them. This package adds two external agents
(`BaseAgent`: the loop stays outside the sandbox, which keeps `no-network` and lets a trainer see the tokens):

| Agent | Import path | Harness |
|---|---|---|
| `umr-tools` | `umr_gym.agent:UMRToolAgent` | UMR harness. Each `umr` subcommand is a native tool (`umr_show`, `umr_step` with the options of `umr step` as arguments, `umr_undo`, `umr_route`) plus `finish`. No shell. At most 32 `umr` calls; malformed calls count. |
| `umr-direct` | `umr_gym.agent:UMRDirectAgent` | Direct harness. One `submit_route` tool with the whole route; it is saved with `umr submit` without running, and the verifier replays it. |

Both follow Harbor's conventions for custom agents: OpenAI-compatible connection resolved from `-m`,
`--base-url` and `--api-key-name` (model name passed to LiteLLM verbatim), options through `--ak`
(`budget`, `temperature`, `top_p`, `max_tokens`, default 32,768 per response including reasoning,
`command_timeout_sec`, `keep_reasoning`), an ATIF trajectory in `agent/trajectory.json`, and token usage in
the trial result. The loop, tool schemas and prompts are in `umr_gym/harness.py` (standard library only);
tool arguments map one to one onto `umr step` arguments (`step_argv`, `step_arguments`).

```bash
env -u E2B_API_KEY uv run harbor run -p ../../datasets/umr-gym-pilot -a umr_gym.agent:UMRToolAgent \
  -m openai/deepseek-v4.1-flash --base-url "$TEACHER_BASE_URL" --api-key-name TEACHER_API_KEY --env-file ../../.env \
  -e umr_gym.e2b:LoginE2BEnvironment --ek prebuilt_template_id=umr-gym-base:0.1.0 -n 8 -o ../../jobs \
  --job-name 20261207_umr-gym-pilot_umr-tools-deepseek-v4.1-flash_e2b_k1
```

**Without a sandbox.** `python -m umr_gym.local run` plays the same episode loop on the same task
directories, but runs `umr` and the verifier from the project venv in a work directory per trial. The
model still gets only the `umr` tools, so this is safe on the training host and needs no E2B or Docker.
`python -m umr_gym.local replay <harbor-job>` re-executes every tool call of a Harbor job locally and
checks that each observation and the final reward are identical (`parity.json`).

```bash
uv run python -m umr_gym.local run -p ../../datasets/umr-gym-pilot -a umr-tools \
  -m openai/deepseek-v4.1-flash --base-url "$TEACHER_BASE_URL" --api-key-name TEACHER_API_KEY --env-file ../../.env \
  -n 16 -o ../../jobs --job-name 20261207_umr-gym-pilot_umr-tools-deepseek-v4.1-flash_local_k1
uv run python -m umr_gym.local replay ../../jobs/20261207_umr-gym-pilot_umr-tools-deepseek-v4.1-flash_e2b_k1
```

`uv run pytest` checks the harness on real tasks: every reference step survives the tool-argument round
trip, the reference routes played through both harnesses earn reward 1.0, and the trajectories pass
Harbor's ATIF validator.

## E2B without an API key

`umr_gym.e2b:LoginE2BEnvironment` is Harbor 0.28's E2B environment with one change. When `E2B_API_KEY` is
unset, it signs every E2B API request with the OAuth token of `e2b auth login` (`~/.e2b/config.json`, or
`E2B_LOGIN_CONFIG`) and sets `E2B_DOMAIN` to the login's project domain. The token lives 60 minutes. It is
refreshed before expiry with the CLI's protocol and lock, and written back to the config file. When
`E2B_API_KEY` is set, the class behaves exactly like Harbor's `e2b` environment.

Every task runs the shared base image. On E2B that image is a prebuilt template with the Docker tag's name,
`umr-gym-base:<version>`. It is built once from `docker/umr-gym/Dockerfile` with the repository root as
context. Harbor then starts every trial and every separate verifier from it, and uploads the task's
`environment/` files to `/app`. No per-task template is built.

```bash
e2b auth login            # once per machine
cd adapters/umr-gym && uv sync
# once per base-image version: build, then smoke-test one offline sandbox (about a minute)
env -u E2B_API_KEY uv run python -m umr_gym.e2b build-template
env -u E2B_API_KEY uv run harbor run -p ../../datasets/umr-gym-pilot -a oracle -k 5 -n 16 \
  -e umr_gym.e2b:LoginE2BEnvironment --ek prebuilt_template_id=umr-gym-base:0.1.0 -o ../../jobs \
  --job-name 20261207_umr-gym-pilot_oracle_e2b_k5
```

Rebuild the template, like the Docker image, whenever `src/mechprover` or the executor changes. Harbor
warns that the task's `cpus`, `memory_mb` and `docker_image` are ignored; the template carries 1 vCPU and
2 GB (`--cpus`, `--memory-mb`). E2B applies a Dockerfile's `ENV` only during the build, so `umr` falls back to
its default work directory `/app`. The Dockerfile sets `USER root` because E2B's default user is `user`.

Every refresh replaces the refresh token, so a copy of `config.json` on a second machine stops working after
the first refresh on either side. Log in separately on each machine.
`harbor` here is the pinned 0.28.0 in this package's environment, not the global tool.

## Notes

- Parity experiments do not apply: UMR-Gym has no original harness to match. `parity_experiment.json` and
  `adapter_metadata.json` are the unfilled scaffold files.
- `environment/` must not contain a Dockerfile. With one present, Harbor builds it, skips the upload of the
  loose files and, on E2B, builds one template per task.
