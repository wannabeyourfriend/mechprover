# MechProver

MechProver turns a verified chemical mechanism into a sequence of tool calls for supervised fine-tuning. The same route can be expressed as individual steps, explicit pairs, reusable two-step skills or compositions of those skills.

## Run a self-contained example

Use Python 3.12. The checkout includes the UMR language runtime, resources, public examples and catalogue. Install the pinned Python dependencies once. The following demo then runs on CPU without credentials, a model download, a reference clone or private data.

~~~sh
uv sync --frozen --extra data
.venv/bin/python -m umr vendor/UMR-Language/examples/paper-1.0/substitution.umr
.venv/bin/python -m mechprover.train.action_prefix --out outputs/public-demo
.venv/bin/python -m pytest -q tests/test_action_prefix.py
~~~

Open [the generated examples](outputs/public-demo/examples.md) after running the command. Each output directory is a new release. Pick a fresh directory on a second run. The default uses the original event explanations from the public UMR catalogue and marks the records as demonstrations.

The first case is a four-event Mannich mechanism, entry `toc-173`. Its first and last events both use the same two electron moves. In the first state nitrogen forms a bond to carbon. In the last state the same atoms already share a bond, so the move increases its order. The intermediate states determine which explanation fits.

| Encoding | Model decisions before finish | Executor steps | States returned |
| --- | ---: | ---: | --- |
| Primitive | 4 | 4 | 1, 2, 3, 4 |
| Public Skill-16 | 2 | 4 | 2, 4 |
| Public Recursive | 1 | 4 | 4 |

The public example library is mined from 238 strict JSON programs with distinct catalogue entries as support groups. It contains 16 pairs and five compositions. The private experiment uses its own 16 pairs and 16 compositions. IDs are local to each library. Always use the library shipped alongside the trajectories.

## Synthesize explanations with Qwen4

The OpenRouter run uses the environment variable OPENROUTER_API_KEY. The example below sends only the public Mannich problem. Token counting uses the pinned Qwen3.5-4B tokenizer, downloaded on first use. The output includes one trajectory for each of three representations.

~~~sh
uv sync --frozen --extra data --extra train
.venv/bin/python -m mechprover.train.action_prefix \
  --backend openrouter --task-id umr-toc-173 --arms primitive skill recursive \
  --max-requests 15 --count-tokens --out outputs/teacher-demo
~~~

1. The oracle supplies the next tool name and arguments. The executor checks the expansion against the original steps, observations and final reference.
2. Qwen4-35B-A3B receives a fixed assistant prefix containing that action. It writes a short explanation of one elementary step at a time. It sees the target, reaction conditions, pre-step state and the bond changes for that step. A four-step macro therefore gets four explanations. The code retains the validated action and joins its explanations in order.
3. The student sees the system instructions, menu, task and past tool results. Its supervised assistant turn contains the action prefix and explanation in the reasoning_content field followed by the original structured tool call. The Qwen3.5 chat template renders this as a think block and a tool call. The final finish call has no generated explanation. The student must generate its own actions at evaluation.
4. Every exported assistant turn, including finish and its terminator, contributes to loss. System, user, tool results and role headers are masked. The token check decodes the actual non-masked labels, compares them with the rendered assistant spans, and rejects inputs over 32,768 tokens.

OpenRouter uses assistant-message prefill for a visible explanation with provider reasoning disabled. For a literal prefix inside the teacher's think block, use the vLLM completions endpoint with the text template from [Qwen4 at c93e56b8](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/chat_template.jinja). Set QWEN4_BASE_URL to an OpenAI-compatible base URL ending in /v1, QWEN4_MODEL to the served name, and QWEN4_API_KEY if required.

~~~sh
.venv/bin/python -m mechprover.train.action_prefix \
  --backend vllm --task-id umr-toc-173 --out outputs/vllm-demo
~~~

The fixed prefix and final action are enforced by construction. Text generation uses regular sampling after the prefix. The verifier checks the mechanism, and the text filter checks format and atom coverage. Review the chemical interpretation separately. A valid route can still have an inaccurate explanation.

## Training data and controls

The private experiment uses the following Hugging Face dataset snapshots. Access requires project authorization. The public demo runs independently of these files.

| Dataset | Revision | Inputs |
| --- | --- | --- |
| wannabeyourfriend-hf/mechprover | 87a0f7e7e06373fad200ac97b91ba0d38acc9ece | tasks.jsonl.gz |
| wannabeyourfriend-hf/mechprover-actions | c77382342605dc2c6620452070ebc56e51cde56e | manifest.json, train_order.csv, library.json, primitive.jsonl.gz, skill.jsonl.gz |
| wannabeyourfriend-hf/mechprover-traces | 566bf48932bd3340b0431f91f1761adffe4a3e33 | experiments/action-prefix/qwen4-demo-v1 |

With these snapshots in the indicated folders, use a local teacher to synthesize a small matched comparison.

~~~sh
.venv/bin/python -m mechprover.train.action_prefix \
  --data .work/actions --tasks .work/train/tasks.jsonl.gz \
  --backend vllm --limit 3 --max-requests 48 --count-tokens \
  --arms primitive batch matched_batch skill recursive \
  --shared-primitive --no-student-prefix --out outputs/matched-demo
~~~

- Primitive exposes every step. Generic Batch groups consecutive steps from the left. Matched Batch takes the Skill boundaries and spells out the two steps. Skill falls back to individual steps when a pair is absent.
- For a larger flat library, select --arms skill and --k 32 or --k 64. The private recursive arm starts with the frozen K16 menu. It mines sequences of adjacent macro calls with shared atoms in at least two training groups, ranks them by distinct groups and tasks, and reuses a previously defined prefix as the left child. The longest matching composition is used. All its steps commit together and consume their expanded primitive budget.
- The default samples separately for each encoding. Use --shared-primitive for one common bank of explanations, joined at the chosen boundaries. Use --no-student-prefix to keep the action hint teacher-only. These controls separate the effect of the action representation from changes in wording and repeated action tokens.
- Use --task-id repeatedly to select specific training tasks. Only train contributes to private mining. A limit selects examples after mining the full library, so it does not implement data scaling.

## Outputs and audit

Each arm has a separate gzipped JSONL file for mechprover.train.sft. Each line contains the messages, tool definitions, task ID and synthesis metadata. Use only an arm file as SFT input. The traces file records each step's prefill, bond changes, explanation, provider, request digest, and reported usage. The manifest records file hashes, per-arm counts and supervision totals when requested. The preview displays the first example from each arm and includes the full rendered input when token counting is enabled.

Calls are cached by endpoint and request body under .work/prefix-cache. The request limit counts network attempts including retries. Reuse the cache to resume a run. The manifest distinguishes total cost of retained responses from new charges reported during this invocation. To revise a sentence, pass --revisions with a JSON object mapping its original request_sha256 to short review guidance. This changes the teacher instructions for that step and preserves the original action. Each replacement records its source digest. Keep all private examples, caches, weights and traces out of Git.

Run the interactive evaluator with the corresponding action space and library. The recursive mode uses the same umr_macro API and routes expansions longer than two steps through the atomic sequence command. The Harbor runner has its own environment under adapters/umr-gym.

## Credits

[UMR-Language](vendor/UMR-Language/VENDORED.md) is bundled at 90c09c65b1d5f62028e62a572819aa0a0fb1e2b6. The software is MIT licensed. The named-reaction data and programs by Sirui Shao, Haichuan Tan and UMR contributors are licensed under CC BY 4.0. The demo converts these programs to tool calls and retains the source identifiers, references and attribution. See the [upstream notices](vendor/UMR-Language/NOTICE.md).
