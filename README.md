# MechProver

MechProver trains a small open model to derive organic reaction mechanisms step by step inside the UMR executor, which checks every elementary step. The agent sees the reactants, conditions and recorded product, and finds the intermediates between them. This repo supports five stages:

- UMR language runtime (`umr`)
- Data cleaning and UMR-Gym task generation
- Agent evaluation with and without the executor
- Verified SFT data with a fixed action prefix
- LoRA SFT of Qwen3.5-4B

## Setup

Requirements:

- Python 3.12
- `uv`
- Docker (Harbor runs only) and one A100 80GB (SFT only)
- the private ABSynth-UMR archives and Hugging Face snapshots, for every stage after the public demo

Install dependencies:

```bash
uv sync --frozen --extra data            # add --extra train for token counting and SFT
cp .env.example .env                     # fill in keys
```

Set the variables a stage needs before running it:

```bash
export HF_TOKEN="your_hf_token"                  # private datasets and checkpoints
export OPENROUTER_API_KEY="your_openrouter_key"  # teacher explanations via OpenRouter
export QWEN4_BASE_URL="http://host:port/v1"      # teacher explanations via vLLM
export QWEN4_MODEL="served-model-name"
```

Unpack the ABSynth-UMR archive into `.raw/absynth-cleaned-full-20261204`, or point `bundle_root` in `configs/data.yaml` at another location.

## Run

### 1. UMR language runtime

Execute a native UMR program and replay the named-reaction catalogue. Both run on CPU without credentials:

```bash
.venv/bin/python -m umr vendor/UMR-Language/examples/paper-1.0/substitution.umr
.venv/bin/python vendor/UMR-Language/named_reactions.py --check-all
```

Add `--receipt receipt.json` to save the full execution receipt. `--draw <dir>` renders the path and needs PySide6.

### 2. Data cleaning

```bash
.venv/bin/python -m mechprover.data.clean --config configs/data.yaml
```

Pass `--limit 50` for a smoke run. Upload a split to a private dataset repo:

```bash
.venv/bin/python -m mechprover.data.publish --repo <namespace>/mechprover --part train
```

### 3. UMR-Gym tasks

Build the shared image once, tagged with the version in `pyproject.toml`, then generate Harbor tasks from the cleaned task table:

```bash
docker build -f docker/umr-gym/Dockerfile -t umr-gym-base:0.1.2 .
cd adapters/umr-gym && uv sync
uv run python -m umr_gym.main --splits train --limit 50 --seed 0 --output-dir ../../datasets/umr-gym-pilot
```

Check that every reference solution reaches reward 1.0:

```bash
uv run python -m umr_gym.local oracle -p ../../datasets/umr-gym-pilot
```

### 4. Evaluation

Serve a checkpoint with vLLM, then run an agent with the executor (`umr-tools`) or without it (`umr-direct`):

```bash
vllm serve <checkpoint> --served-model-name qwen3.5-4b-sft --port 8000 --language-model-only \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
cd adapters/umr-gym
uv run python -m umr_gym.local run -p ../../datasets/umr-gym-pilot -a umr-tools \
  -m hosted_vllm/qwen3.5-4b-sft --base-url http://127.0.0.1:8000/v1 \
  -k 1 -n 8 --job-name 20261224_umr-gym-pilot_umr-tools-qwen3.5-4b-sft_local_k1
```

Select the action representation with `--action-space primitive|batch|skill|recursive` and the matching `--library`. Harbor runs use the same tasks:

```bash
uv run harbor run -p ../../datasets/umr-gym-pilot -a oracle -k 5 -n 8 -e docker -o ../../jobs \
  --job-name 20261224_umr-gym-pilot_oracle_docker_k5
```

### 5. SFT data

The public demo converts the UMR catalogue into tool-call trajectories with the original event explanations. It needs no network:

```bash
.venv/bin/python -m mechprover.train.action_prefix --out outputs/public-demo
```

Generate explanations with a teacher instead, through OpenRouter or vLLM:

```bash
.venv/bin/python -m mechprover.train.action_prefix \
  --backend openrouter --task-id umr-toc-173 --arms primitive skill recursive \
  --max-requests 15 --count-tokens --out outputs/teacher-demo
```

With the private snapshots in `.work/actions` and `.work/train`, synthesize a matched comparison:

```bash
.venv/bin/python -m mechprover.train.action_prefix \
  --data .work/actions --tasks .work/train/tasks.jsonl.gz \
  --backend vllm --limit 3 --max-requests 48 --count-tokens \
  --arms primitive batch matched_batch skill recursive \
  --shared-primitive --no-student-prefix --out outputs/matched-demo
```

### 6. SFT

Install the training packages, then train one LoRA adapter per action representation on one A100 80GB:

```bash
uv pip install -r configs/action-sft-requirements.txt
.venv/bin/python -m mechprover.train.sft \
  --data <sft-data>/skill.jsonl.gz --model Qwen/Qwen3.5-4B \
  --out .work/sft/skill/trainer --export .work/sft/skill/adapter --run-name skill-lora \
  --lora-rank 32 --lr 1e-4 --batch-size 16 --epochs 2 --seed 42 --save-steps 100 --offline-log
```

Add `--limit 16 --max-steps 1` for a single-step smoke run. Resume an interrupted run with `--resume-from .work/sft/skill/trainer/checkpoint-<step>`. Without `--lora-rank`, the same module runs full-parameter FSDP training and needs a local checkpoint directory for `--model`.

## Outputs

- `outputs/clean/v1/`: `tasks.jsonl.gz`, `paths.parquet`, `states.parquet`, `log.jsonl` and a `README.md` with the counts and splits
- `datasets/<name>/<task_id>/`: one Harbor task each, with the reference only under `tests/`
- `jobs/<job-name>/`: `config.json`, and per trial `result.json`, `submission.json`, `agent/` and `verifier/reward.json`
- `outputs/<demo>/`: one `<arm>.jsonl.gz` per action representation for `mechprover.train.sft`, plus `traces.jsonl.gz`, `library.json`, `recursive_library.json`, `manifest.json` and `examples.md`
- the `--export` directory of `mechprover.train.sft`: the LoRA adapter or full checkpoint, with `sft_data_stats.json`

## Notes

- `umr` is the UMR 1.0 runtime, bundled as an upstream snapshot under `vendor/UMR-Language`; see [VENDORED.md](vendor/UMR-Language/VENDORED.md).
- Only the `train` split feeds SFT. `dev` selects models, `train_extra` is held back, and `val_id` and `test_id` never train.
- Action representations: Primitive exposes every step. Batch groups consecutive steps from the left. Matched Batch takes the Skill boundaries and spells out both steps. Skill falls back to single steps when a pair is absent. Recursive reuses compositions of Skill calls. Use the library shipped alongside each set of trajectories; its IDs are local to it.
- `--shared-primitive` samples one bank of explanations for all arms. `--no-student-prefix` keeps the action hint teacher-only. Together they separate the effect of the action representation from changes in wording.
- Teacher calls are cached by endpoint and request body under `.work/prefix-cache`. Rerun the same command to resume. `--max-requests` counts network attempts, retries included.
- `umr_gym.local run --resume` continues an interrupted job and keeps finished trials. Harness options must match the original job unless `--allow-resume-override` is passed.
- The verifier reward is 1 for a full solve. Otherwise it gives a quarter for reaching the product, and a quarter times the fraction of reference intermediates matched in order.
- UMR-Gym tasks contain ABSynth-derived data. Keep tasks, caches, weights and traces in private repos and out of Git.

## Credits

[UMR-Language](vendor/UMR-Language/VENDORED.md) is bundled at 90c09c65b1d5f62028e62a572819aa0a0fb1e2b6. The software is MIT licensed. The named-reaction data and programs by Sirui Shao, Haichuan Tan and UMR contributors are licensed under CC BY 4.0. The demo converts these programs to tool calls and retains the source identifiers, references and attribution. See the [upstream notices](vendor/UMR-Language/NOTICE.md).
