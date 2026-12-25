# MechProver

**A chemical agent that derives reaction mechanisms one verified step at a time, and a method that discovers the reusable skills behind them.**

![MechProver overview: the UMR language, a UMR-Gym task, and the agent solving it with a skill](assets/teaser.png)

Given the reactants, conditions and product of a reaction, MechProver finds the intermediates between them. The agent writes each elementary step as electron moves in UMR, an executable mechanism language. An executor checks every step, so an invalid one is rejected with a reason and the structure stays unchanged.

- **UMR, the language.** Four electron moves (`PAIR`, `SPLIT`, `SHIFT`, `FISHHOOK`) and typed events describe polar, radical, pericyclic and organometallic steps.
- **UMR-Gym, the task.** Each task gives the agent the reactants and the product. The reference stays with the verifier.
- **MechProver, the agent.** A language model inspects the structure, applies steps, reads the feedback and undoes mistakes until the route is complete.
- **Skills.** Step sequences that recur across reactions become single calls, and skills compose into larger skills.

## Skill discovery

Different reactions often share the same electron flow. Skill discovery finds these shared fragments in verified mechanisms:

1. **Abstract.** Replace the atom numbers in two consecutive steps with slots, so the same pattern matches in any molecule.
2. **Select.** Keep patterns that connect through a shared atom and occur in at least two independent reactions, ranked by how many reactions they cover.
3. **Compose.** Repeat the search over sequences of skill calls. A composed skill calls two smaller ones and can itself be reused.

The agent calls a skill with a list of atoms. The executor expands it, checks every elementary step, and commits all of them or none.

### Skills compose into transformations

![DIBAL reduction, metal coupling and substitution, each built from two smaller skills](assets/cases.png)

A DIBAL reduction combines an ester reduction with an aldehyde reduction. Metal coupling and substitution are built the same way. The names in the figures are descriptive labels; library entries carry IDs such as `D06` and `R01`.

### Motifs recur across named reactions

![One condensation motif shared by three named reactions, and the Robinson annulation split into three stages](assets/chemical-motifs.png)

The Claisen, Dieckmann and Fiesselmann reactions share one condensation motif: enolate formation, addition and alkoxide elimination. The Robinson annulation splits into a Michael addition, an intramolecular aldol addition and a dehydration.

## Quick start

You need Python 3.12 and [`uv`](https://docs.astral.sh/uv/). Everything in this section runs on a CPU without credentials.

```bash
uv sync --frozen
```

### Discover skills

Mine the bundled catalogue of named reactions:

```bash
uv run python -m mechprover.skills --out outputs/skills
```

This writes 16 two-step skills to `library.json`. `recursive_library.json` adds 5 composed skills of four to six steps. The skill in the overview figure is `D06`, addition followed by elimination:

```json
{"steps": [{"moves": "PAIR($1,$2); SPLIT($2,$3->$3)"},
           {"moves": "PAIR($3,$2); SPLIT($2,$4->$4)"}], "arity": 4}
```

It occurs in nine catalogue reactions, including the Schotten–Baumann reaction, the Curtius rearrangement and the Swern oxidation.

### Solve a mechanism by hand

Fetch [FukuyamaBench](https://github.com/HaCTang/ReactionMechanismReasoning) and convert it into UMR-Gym tasks. 303 of its 319 cases convert:

```bash
git clone https://github.com/HaCTang/ReactionMechanismReasoning .refs/ReactionMechanismReasoning
git -C .refs/ReactionMechanismReasoning checkout 3a09d358d59e788b9364e4832803069626c517f9
uv run python -m mechprover.eval.fukuyama --out outputs/fukuyama/tasks.jsonl.gz
(cd adapters/umr-gym && uv run python -m umr_gym.main \
  --tasks-file ../../outputs/fukuyama/tasks.jsonl.gz --output-dir ../../datasets/fukuyama)
```

Task `fukuyama-A001` is the base hydrolysis of a methyl ester. The agent works with the same `umr` commands:

```bash
export UMR_WORKDIR=datasets/fukuyama/fukuyama-A001/environment
uv run umr show
uv run umr step "PAIR(14,3)"                     # REJECTED: Octet exceeded at atom 3: 10
uv run umr step "PAIR(14,3); SPLIT(3,4->4)"      # hydroxide adds to the ester
uv run umr step "PAIR(4,3); SPLIT(3,2->2)"       # methoxide leaves
uv run umr step "PAIR(15,24); SPLIT(24,14->14)"  # a second hydroxide takes the acid proton
uv run umr step "PAIR(14,16)"                    # protonation gives the recorded acid
```

The second and third commands are exactly `D06` on atoms 14, 3, 4 and 2. Score the finished route:

```bash
uv run python -m mechprover.env.verifier --out outputs/fukuyama/A001 \
  --reference datasets/fukuyama/fukuyama-A001/tests/reference.json \
  --route datasets/fukuyama/fukuyama-A001/environment/route.json
```

The verifier replays the route and reports `"reward": 1.0`.

## Run the agent

Any model behind an OpenAI-compatible endpoint with tool calling can drive the agent:

```bash
cd adapters/umr-gym
export MODEL_API_KEY="your_key"
uv run python -m umr_gym.local run -p ../../datasets/fukuyama -a umr-tools \
  -m openai/<model> --base-url <endpoint> --api-key-name MODEL_API_KEY \
  --action-space recursive --library ../../outputs/skills/recursive_library.json \
  --limit 10 --job-name fukuyama_recursive
```

| Setting | What the agent can do |
|---|---|
| `--action-space primitive` | One elementary step per call |
| `--action-space skill --library …/library.json` | Elementary steps and two-step skills |
| `--action-space recursive --library …/recursive_library.json` | Elementary steps, skills and composed skills |
| `-a umr-direct` | Write the whole route at once, without executor feedback |

Results go to `jobs/<job-name>/`, with the trajectory, submitted route and reward of every trial. `--resume` continues an interrupted job. The [adapter guide](adapters/umr-gym/README.md) covers sandboxed runs with Harbor on Docker or E2B.

A route earns a reward of 1 when it passes every check. Otherwise it earns up to 0.5: a quarter for reaching the product, and up to a quarter for the reference intermediates matched in order.

## Repository layout

| Path | Contents |
|---|---|
| `src/mechprover/env/` | Executor session, `umr` command and verifier |
| `src/mechprover/skills.py` | Skill discovery on the public catalogue |
| `src/mechprover/eval/` | FukuyamaBench conversion and scoring |
| `adapters/umr-gym/` | Task generator, agent loop and runners |
| `vendor/UMR-Language/` | The UMR runtime and the named-reaction catalogue |

To execute a UMR program directly, run `uv run python -m umr vendor/UMR-Language/examples/paper-1.0/substitution.umr`.

## Credits

[UMR-Language](vendor/UMR-Language/VENDORED.md) is bundled at commit `90c09c65`. Its software is MIT licensed. The named-reaction data and programs by Sirui Shao, Haichuan Tan and UMR contributors are licensed under CC BY 4.0; see the [upstream notices](vendor/UMR-Language/NOTICE.md). Skill discovery mines these programs and replaces their atom numbers with slots. FukuyamaBench is licensed under Apache-2.0 and is downloaded separately.
