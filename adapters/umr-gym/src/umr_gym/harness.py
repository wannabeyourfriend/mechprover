import argparse
import asyncio
import json
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from umr_gym.actions import Actions, COMPOSITE

# Standard library only: the Harbor agent, the local runner and the RL environment all import this module.

BUDGET = 128  # umr calls per episode; served with the model's native 262,144-token context
MAX_OBSERVATION_CHARS = 20_000
MAX_FORMAT_ERRORS = 3
# Auto-healing as in MiroThinker's orchestrator (apps/miroflow-agent): a response the harness cannot use (no tool
# call, a call that cannot run, a step identical to one rejected on the unchanged state) is discarded and the turn
# re-sampled, up to MAX_ROLLBACKS times in a row; after that the response is answered with feedback instead.
MAX_ROLLBACKS = 5
# When the loop ends without `finish`, one more turn asks for the final answer: the complete route through
# submit_route, re-asked up to FINAL_ANSWER_RETRIES times. If the history no longer fits, all but the last
# KEEP_TOOL_RESULTS tool results and older reasoning are dropped from what the model sees.
FINAL_ANSWER_RETRIES = 3
KEEP_TOOL_RESULTS = 5
TOOL_RETRIES = 3  # attempts when `umr` itself fails to run (timeout, crash), with backoff
OMITTED = "Tool result omitted to save tokens."
FINAL_REASONS = {
    "budget": "You have used all {budget} umr calls.",
    "context": "The conversation has reached the model's context limit.",
    "no_tool_call": "Your recent responses contained no tool call.",
    "max_turns": "The episode has reached its turn limit.",
}
FINAL_ANSWER = ("{reason} No more umr calls will run. Give your final answer now: call submit_route once with the "
                "complete mechanism, every step in order from the starting inventory to the recorded product, "
                "including the steps already accepted. Do not call any other tool.")

# One row per `umr step` option, in the order mechprover.env.tool.step_argv writes them.
# (tool argument, umr flag, JSON type, description); `moves` is the positional argument.
STEP_FIELDS = [
    ("moves", None, "string",
     "Electron moves of one elementary step, separated by ';', e.g. 'PAIR(1,2); SPLIT(2,3->3)'. "
     "Omit when `event` or `template` supplies the moves."),
    ("type", "--type", "string", "Event type; POLAR when omitted. The task lists the others."),
    ("reverse", "--reverse", "boolean", "Run the pericyclic template in the retro direction."),
    ("phase", "--phase", "string", "Switch to a later declared phase; stays in effect for later steps."),
    ("event", "--event", "string", "Named general event; the executor compiles its moves from `roles`."),
    ("roles", "--roles", "string", "Roles of the general event, 'role=atom,...'."),
    ("bind", "--bind", "string", "Role bindings checked by typed events, 'role=atom,...'; several atoms "
                                 "of one role are joined with '/', e.g. 'diene=1/2/3/4,dienophile=22/23'."),
    ("template", "--template", "string", "Pericyclic template id, e.g. DA_4_2."),
    ("region", "--region", "string", "Atoms of the pericyclic region, 'a,b,c,...'."),
    ("rule", "--rule", "string", "Rule template, e.g. LEWIS_ASSOCIATION or LEWIS_DISSOCIATION."),
    ("geometry", "--geometry", "array",
     "Stereochemical outcomes, one 'kind:atoms:orientation:reference_atoms' string per stereocenter."),
]
FLAGS = {name: flag for name, flag, _, _ in STEP_FIELDS}


def step_schema() -> dict:
    properties = {}
    for name, _, kind, description in STEP_FIELDS:
        prop = {"type": kind, "description": description}
        if kind == "array":
            prop["items"] = {"type": "string"}
        properties[name] = prop
    return {"type": "object", "properties": properties, "additionalProperties": False}


def function(name: str, description: str, parameters: dict | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": parameters or {"type": "object", "properties": {}, "additionalProperties": False}}}


UMR_TOOLS = [
    function("umr_show", "`umr show`: print the current state and whether the recorded product is present."),
    function("umr_step", "`umr step`: apply one elementary step. Returns ACCEPTED and the new state, or "
                         "REJECTED and the failed check (state unchanged).", step_schema()),
    function("umr_undo", "`umr undo`: revert the last accepted step."),
    function("umr_route", "`umr route`: list the accepted steps."),
    function("finish", "End the episode. Call it once the recorded product is present with matching "
                       "stereochemistry, or when no further progress is possible."),
]
DIRECT_TOOLS = [
    function("submit_route", "Submit the complete route, in order. It is saved without being run; the grader "
                             "replays it from the starting inventory.",
             {"type": "object", "properties": {"steps": {"type": "array", "items": step_schema()}},
              "required": ["steps"], "additionalProperties": False}),
]

SYSTEM_PROMPTS = {
    "umr": (
        "You reconstruct a reaction mechanism with the UMR executor. The task below describes the `umr` command; "
        "each `umr` subcommand is available to you as a tool: umr_show, umr_step (its arguments are the options "
        "of `umr step`), umr_undo and umr_route. Apply one elementary step at a time and read the executor's "
        "answer before the next step. When umr_show or an accepted step reports the recorded product present "
        "with matching stereochemistry, call finish. You have at most {budget} umr calls."
    ),
    "direct": (
        "Reconstruct the complete reaction mechanism without an interactive executor. "
        "Submit all elementary steps in order in a single submit_route call. "
        "The grader replays the route only after submission."
    ),
}


def direct_instruction(instruction: str) -> str:
    reaction = instruction.index("## Reaction\n")
    commands = instruction.index("## The `umr` command\n", reaction)
    facts = instruction[reaction:commands].rstrip()
    facts = facts.replace("The executor starts from this Lewis structure. Every command",
                          "Start from this Lewis structure. Every step")
    facts = facts.replace("`--phase <id>`", "the `phase` field of a step")
    moves = instruction.index("- `PAIR(a,b)`", commands)
    example = instruction.index("Example:", moves)
    grading = instruction.index("- The grader replays", example)
    return f"""# Reconstruct the complete reaction mechanism

Plan the full route from the starting inventory to the recorded product. No intermediate states or
feedback will be provided. Call `submit_route` once with a `steps` array containing every elementary
step in order, including the last step that forms the product.

{facts}

## Step format

Each element of `steps` is a JSON object. Separate electron moves within one `moves` string with `;`.

{instruction[moves:example].rstrip()}

The optional `type` field defaults to `POLAR`. Other types are `PROTON_TRANSFER`, `SN2`, `E2`,
`E1_IONIZATION`, `E1_ELIMINATION`, `E1CB_DEPROTONATION`, `E1CB_ELIMINATION`, `CARBONYL_ADDITION`,
`HETEROLYSIS`, `COORDINATION`, `PERICYCLIC` and `SET`.
Supply required role bindings in `bind`, for example `"acid=37,base=18,hydrogen=38"`.
Use `/` for several atoms in a role. A named `event` with `roles` or a pericyclic `template` with
`region` can supply the moves. Use `reverse` for the retro direction, `rule` for a rule template,
and `geometry` for an array of stereochemical outcomes, one string per stereocenter.

## Rules and scoring

{instruction[grading:]}"""


def as_text(name: str, value: Any) -> str:
    """Lenient but deterministic coercion of tool arguments to the `umr` string forms."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a string, not a boolean")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, list) and all(isinstance(v, int | str) for v in value):
        return ",".join(map(str, value))
    if isinstance(value, dict):
        return ",".join(f"{k}={'/'.join(map(str, v)) if isinstance(v, list) else v}" for k, v in value.items())
    raise ValueError(f"{name} has an unsupported value {value!r}")


def step_argv(arguments: dict) -> list[str]:
    """umr_step arguments -> `umr step` argument list (without the leading 'step')."""
    unknown = sorted(set(arguments) - set(FLAGS))
    if unknown:
        raise ValueError(f"unknown argument(s) {', '.join(unknown)}")
    argv = []
    for name, flag, kind, _ in STEP_FIELDS:
        value = arguments.get(name)
        # Empty strings pass through: the reference routes write `--roles ""` for events without roles.
        if value is None or value is False or value == []:
            continue
        if kind == "boolean":
            if value is not True:
                raise ValueError(f"{name} must be true or false")
            argv.append(flag)
        elif kind == "array":
            for item in value if isinstance(value, list) else [value]:
                argv += [flag, as_text(name, item)]
        elif flag is None:
            argv.append(as_text(name, value))
        else:
            argv += [flag, as_text(name, value)]
    return argv


def _step_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="umr step", add_help=False, exit_on_error=False)
    for name, flag, kind, _ in STEP_FIELDS:
        if flag is None:
            parser.add_argument(name, nargs="?")
        elif kind == "boolean":
            parser.add_argument(flag, dest=name, action="store_true")
        elif kind == "array":
            parser.add_argument(flag, dest=name, action="append")
        else:
            parser.add_argument(flag, dest=name)
    return parser


def step_arguments(argv: list[str]) -> dict:
    """`umr step` argument list -> umr_step arguments; inverse of step_argv for the oracle routes."""
    parsed = vars(_step_parser().parse_args(argv))
    return {k: v for k, v in parsed.items() if v not in (None, False, [])}


def action_tools(actions: Actions) -> list[dict]:
    if actions.mode == "primitive":
        return UMR_TOOLS
    if actions.mode == "batch":
        extra = function("umr_batch", "Execute two consecutive steps atomically.", {
            "type":"object", "properties":{"steps":{"type":"array", "items":step_schema(), "minItems":2, "maxItems":2}},
            "required":["steps"], "additionalProperties":False})
    else:
        extra = function("umr_macro", "Apply one listed skill to ordered atom IDs.", {
            "type":"object", "properties":{"id":{"type":"string","enum":list(actions.library)},
                "atoms":{"type":"array","items":{"type":"integer","minimum":1},"uniqueItems":True}},
            "required":["id","atoms"], "additionalProperties":False})
    base = [tool for tool in UMR_TOOLS if not (actions.macro_only and tool["function"]["name"] in {"umr_step", "umr_undo"})]
    return [*base, extra]


def command_argv(name: str, arguments: dict, actions: Actions | None = None) -> list[str]:
    """A umr_* tool call -> the full `umr` argument list."""
    if name == "umr_step":
        return ["step", *step_argv(arguments)]
    if name in COMPOSITE:
        if not actions:
            raise ValueError("Paired actions disabled")
        steps = actions.expand(name, arguments)
        return ["pair" if len(steps) == 2 else "sequence", json.dumps([step_argv(s) for s in steps])]
    if arguments:
        raise ValueError(f"{name} takes no arguments")
    return [name.removeprefix("umr_")]


def observation(stdout: str, stderr: str = "") -> str:
    text = "\n".join(part.rstrip() for part in (stdout, stderr) if part and part.strip()) or "(no output)"
    if len(text) <= MAX_OBSERVATION_CHARS:
        return text
    half = MAX_OBSERVATION_CHARS // 2
    return f"{text[:half]}\n... [{len(text) - MAX_OBSERVATION_CHARS} characters omitted] ...\n{text[-half:]}"


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text as the model wrote it


@dataclass
class Completion:
    content: str
    tool_calls: list[ToolCall]
    reasoning: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)  # prompt_tokens, completion_tokens, cached_tokens, cost_usd
    message: dict[str, Any] | None = None  # the provider's own assistant message, kept verbatim in the history
    finish_reason: str | None = None  # "length" when the response hit the token limit
    forced_close: str | None = None  # "length" or "loop_detected" when thinking was force-closed


class ContextExceeded(Exception):
    """Raised by a completer when the conversation no longer fits the model's context."""


class ToolUnavailable(Exception):
    """Raised by a backend when `umr` itself did not run (timeout, crash), as opposed to the executor's answer."""


Complete = Callable[[list[dict], list[dict]], Awaitable[Completion]]
Execute = Callable[[list[str]], Awaitable[str]]
Submit = Callable[[list[list[str]]], Awaitable[str]]


@dataclass
class Turn:
    completion: Completion
    calls: list[tuple[ToolCall, dict | None, str]]  # (call, parsed arguments, observation)
    hint: str | None = None  # reminder sent after a turn without a tool call
    prompt: str | None = None  # user message sent before this turn (the final-answer request)


@dataclass
class Episode:
    mode: str
    messages: list[dict]
    turns: list[Turn] = field(default_factory=list)
    n_calls: int = 0
    stop_reason: str = ""  # why the tool loop ended
    final_answer: str | None = None  # "submitted" or "failed" when a final answer was requested
    rollbacks: Counter = field(default_factory=Counter)  # discarded responses by cause
    forced_closes: Counter = field(default_factory=Counter)  # turns where thinking was force-closed by cause
    discarded: list[Completion] = field(default_factory=list)
    tool_retries: int = 0
    actions: Actions | None = None
    decisions: int = 0

    def usage(self) -> dict[str, float]:
        keys = ("prompt_tokens", "completion_tokens", "cached_tokens", "cost_usd")
        completions = [t.completion for t in self.turns] + self.discarded
        return {k: sum(c.usage.get(k) or 0 for c in completions) for k in keys}


def assistant_message(completion: Completion) -> dict:
    """OpenAI-format assistant message, unless the completer kept the provider's own message."""
    if completion.message is not None:
        return completion.message
    message: dict[str, Any] = {"role": "assistant", "content": completion.content or None}
    if completion.tool_calls:
        message["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": c.arguments}}
                                 for c in completion.tool_calls]
    return message


def parse_arguments(call: ToolCall) -> dict:
    arguments = json.loads(call.arguments or "{}")
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be a JSON object")
    return arguments


def route_argv(arguments: dict) -> list[list[str]]:
    steps = arguments.get("steps")
    if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
        raise ValueError("steps must be a list of step objects")
    return [step_argv(s) for s in steps]


def checked(call: ToolCall, names: set[str], actions: Actions | None = None) -> dict:
    """Arguments of a call the backend can run; ValueError (or JSONDecodeError) otherwise."""
    arguments = parse_arguments(call)
    if call.name not in names:
        raise ValueError(f"unknown tool {call.name}")
    if call.name == "submit_route":
        route_argv(arguments)
    elif call.name != "finish":
        command_argv(call.name, arguments, actions)
    return arguments


def step_key(call: ToolCall, arguments: dict) -> str | None:
    return json.dumps([call.name, arguments], sort_keys=True) if call.name in COMPOSITE | {"umr_step"} else None


def unusable(completion: Completion, names: set[str], refused: set[str], actions: Actions | None = None) -> str | None:
    """Why the harness would rather re-sample this response, or None."""
    if not completion.tool_calls:
        return "truncated" if completion.finish_reason == "length" else "no_tool_call"
    for call in completion.tool_calls:
        try:
            arguments = checked(call, names, actions)
        except (ValueError, json.JSONDecodeError):
            return "invalid_call"
        if step_key(call, arguments) in refused:
            return "repeated_rejected_step"  # the state is unchanged, so the executor would reject it again
    return None


async def run_tool(execute: Execute, argv: list[str], episode: Episode) -> str:
    for attempt in range(1, TOOL_RETRIES + 1):
        try:
            return await execute(argv)
        except ToolUnavailable as exc:
            episode.tool_retries += 1
            if attempt == TOOL_RETRIES:
                return f"Tool error: `umr {argv[0]}` failed to run {TOOL_RETRIES} times: {exc}"
            await asyncio.sleep(2 ** attempt)


def compact(messages: list[dict], keep: int) -> list[dict]:
    """The history with all but the last `keep` tool results omitted and the reasoning of older turns dropped."""
    tools = [i for i, m in enumerate(messages) if m["role"] == "tool"]
    assistants = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    old_tools, old_assistants = set(tools[:len(tools) - keep]), set(assistants[:len(assistants) - keep])
    return [{**m, "content": OMITTED} if i in old_tools
            else {k: v for k, v in m.items() if k not in ("reasoning_content", "reasoning")} if i in old_assistants
            else m for i, m in enumerate(messages)]


async def request_final_answer(episode: Episode, complete: Complete, submit: Submit, budget: int) -> None:
    """One more turn after the tool loop: the complete route through submit_route, which replaces the route file."""
    prompt = FINAL_ANSWER.format(reason=FINAL_REASONS[episode.stop_reason].format(budget=budget))
    history = episode.messages[:-1] if episode.messages[-1]["role"] == "user" else list(episode.messages)
    if episode.stop_reason == "context":
        history = compact(history, KEEP_TOOL_RESULTS)
    history.append({"role": "user", "content": prompt})
    episode.final_answer = "failed"  # until a usable submission arrives
    shrunk = False
    for _ in range(FINAL_ANSWER_RETRIES):
        try:
            completion = await complete(history, DIRECT_TOOLS)
        except ContextExceeded:
            if shrunk:
                return
            history, shrunk = compact(history, 1), True
            continue
        call = next((c for c in completion.tool_calls if c.name == "submit_route"), None)
        try:
            arguments = checked(call, {"submit_route"}) if call else None
        except (ValueError, json.JSONDecodeError):
            arguments = None
        if arguments is None:
            episode.rollbacks["final_answer"] += 1
            episode.discarded.append(completion)
            continue
        text = await submit(route_argv(arguments))
        episode.turns.append(Turn(completion, [(call, arguments, text)], prompt=prompt))
        episode.messages += [{"role": "user", "content": prompt}, assistant_message(completion),
                             {"role": "tool", "tool_call_id": call.id, "content": text}]
        episode.final_answer = "submitted"
        return


async def run_episode(instruction: str, complete: Complete, *, mode: Literal["umr", "direct"],
                      execute: Execute | None = None, submit: Submit | None = None, budget: int = BUDGET,
                      max_rollbacks: int = MAX_ROLLBACKS, final_answer: bool = True,
                      max_turns: int | None = None, actions: Actions | None = None) -> Episode:
    """One episode of the UMR or direct harness; the backend decides where `umr` runs.

    max_rollbacks=0 and final_answer=False give the harness of the teacher rollouts before 2026-12-07."""
    tools = UMR_TOOLS if mode == "umr" else DIRECT_TOOLS
    if actions:
        if mode != "umr":
            raise ValueError("Action abstractions require umr-tools")
        tools = action_tools(actions)
        final_answer = False
    names = {t["function"]["name"] for t in tools}
    if mode == "direct":
        instruction = direct_instruction(instruction)
    system = actions.system(budget) if actions else SYSTEM_PROMPTS[mode].format(budget=budget)
    episode = Episode(mode, [{"role": "system", "content": system},
                             {"role": "user", "content": instruction}], actions=actions)
    max_turns = max_turns or (budget + MAX_FORMAT_ERRORS if mode == "umr" else MAX_FORMAT_ERRORS)
    format_errors = rollbacks = 0
    refused: set[str] = set()  # umr_step calls rejected since the state last changed
    stop = None
    while stop is None:
        if len(episode.turns) >= max_turns:
            stop = "max_turns"
            break
        try:
            completion = await complete(episode.messages, tools)
        except ContextExceeded:
            stop = "context"
            break
        if completion.forced_close:
            episode.forced_closes[completion.forced_close] += 1
        problem = unusable(completion, names, refused, actions)
        # Do not burn expensive rollbacks on a turn that already hit the token limit (especially after force-close).
        if problem and problem != "truncated" and rollbacks < max_rollbacks:
            rollbacks += 1
            episode.rollbacks[problem] += 1
            episode.discarded.append(completion)
            continue
        if problem == "truncated" and not completion.forced_close and rollbacks < max_rollbacks:
            rollbacks += 1
            episode.rollbacks[problem] += 1
            episode.discarded.append(completion)
            continue
        rollbacks = 0
        episode.messages.append(assistant_message(completion))
        turn = Turn(completion, [])
        episode.turns.append(turn)
        if not completion.tool_calls:
            format_errors += 1
            if format_errors >= MAX_FORMAT_ERRORS:
                stop = "no_tool_call"
                break
            turn.hint = ("Call submit_route once with the complete steps array in order." if mode == "direct"
                         else "Respond with a tool call; call finish to end.")
            if completion.finish_reason == "length":
                turn.hint = "Your response reached the token limit before a tool call. " + turn.hint
            episode.messages.append({"role": "user", "content": turn.hint})
            continue
        format_errors = 0
        for call in completion.tool_calls:
            arguments, text = None, None
            if actions and (stop or episode.n_calls >= budget):
                text = "Not run: the episode already ended."
                turn.calls.append((call, arguments, text))
                episode.messages.append({"role":"tool", "tool_call_id":call.id, "content":text})
                continue
            cost = 2 if call.name in COMPOSITE else 1
            if actions and call.name != "finish":
                episode.decisions += 1
            try:
                # A known macro costs its full expanded length even when its atoms are bound incorrectly.
                if actions and actions.mode == "recursive" and call.name == "umr_macro":
                    key = parse_arguments(call).get("id")
                    if isinstance(key, str) and key in actions.library:
                        cost = actions.width(key)
                arguments = checked(call, names, actions)
                if call.name == "finish":
                    stop, text = "finish", "Episode finished."
                elif call.name == "submit_route":
                    text, stop = await submit(route_argv(arguments)), "submitted"
                elif stop or episode.n_calls >= budget:
                    text = ("Not run: the episode already ended." if stop
                            else f"Not run: the budget of {budget} umr calls is used up.")
                elif episode.n_calls + cost > budget:
                    episode.n_calls = budget
                    kind = "paired" if cost == 2 else "recursive"
                    text = f"Not run: {kind} action exceeds remaining primitive budget."
                else:
                    text = await run_tool(execute, command_argv(call.name, arguments, actions), episode)
                    episode.n_calls += cost
                    if text.startswith(("ACCEPTED", "Reverted")):
                        refused.clear()
                    elif text.startswith("REJECTED") and (key := step_key(call, arguments)):
                        refused.add(key)
            except (ValueError, json.JSONDecodeError) as exc:
                if mode == "umr" and call.name.startswith("umr_"):
                    episode.n_calls = min(budget, episode.n_calls + cost)
                text = f"Invalid call to {call.name}: {exc}"
            turn.calls.append((call, arguments, text))
            episode.messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
        if stop is None and mode == "umr" and episode.n_calls >= budget:
            stop = "budget"
    episode.stop_reason = stop
    if final_answer and mode == "umr" and stop != "finish":
        await request_final_answer(episode, complete, submit, budget)
    return episode
