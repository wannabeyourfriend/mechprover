# MechProver

**A chemical agent that derives reaction mechanisms one verified step at a time, and discovers the reusable skills behind them.**

![MechProver overview: the UMR language, a UMR-Gym task, and the agent solving it with a skill](assets/teaser.png)

Given the reactants, conditions and product of a reaction, MechProver finds the intermediates between them. The agent writes each elementary step as electron moves in UMR, an executable mechanism language. An executor checks every step and rejects invalid ones with a reason.

## Skill discovery

Different reactions often share the same electron flow. MechProver mines step patterns that recur across verified mechanisms, replaces their atom numbers with slots, and turns them into skills the agent can call. Every step inside a skill is still checked.

**Skills compose into transformations.** A DIBAL reduction combines an ester reduction with an aldehyde reduction.

![DIBAL reduction, metal coupling and substitution, each built from two smaller skills](assets/cases.png)

**Motifs recur across named reactions.** The Claisen, Dieckmann and Fiesselmann reactions share one condensation motif.

![One condensation motif shared by three named reactions, and the Robinson annulation split into three stages](assets/chemical-motifs.png)

## Quick start

Install with Python 3.12 and [`uv`](https://docs.astral.sh/uv/), then mine skills from the bundled catalogue of named reactions:

```bash
uv sync --frozen
uv run python -m mechprover.skills --out outputs/skills
```

Build tasks from [FukuyamaBench](https://github.com/HaCTang/ReactionMechanismReasoning):

```bash
git clone https://github.com/HaCTang/ReactionMechanismReasoning .refs/ReactionMechanismReasoning
git -C .refs/ReactionMechanismReasoning checkout 3a09d358d59e788b9364e4832803069626c517f9
uv run python -m mechprover.eval.fukuyama --out outputs/fukuyama/tasks.jsonl.gz
cd adapters/umr-gym
uv run python -m umr_gym.main --tasks-file ../../outputs/fukuyama/tasks.jsonl.gz --output-dir ../../datasets/fukuyama
```

Run the agent from the same directory, with any tool-calling model behind an OpenAI-compatible endpoint:

```bash
export MODEL_API_KEY="your_key"
uv run python -m umr_gym.local run -p ../../datasets/fukuyama -a umr-tools \
  -m openai/<model> --base-url <endpoint> --api-key-name MODEL_API_KEY \
  --action-space recursive --library ../../outputs/skills/recursive_library.json \
  --limit 10 --job-name fukuyama_recursive
```

Trajectories, routes and rewards are written to `jobs/<job-name>/`. See the [adapter guide](adapters/umr-gym/README.md) for more options and sandboxed runs.

## Credits

[UMR-Language](vendor/UMR-Language/VENDORED.md) is bundled under the MIT license. Its named-reaction data and programs, by Sirui Shao, Haichuan Tan and UMR contributors, are licensed under [CC BY 4.0](vendor/UMR-Language/NOTICE.md); skill discovery adapts them by replacing atom numbers with slots. FukuyamaBench is licensed under Apache-2.0.
