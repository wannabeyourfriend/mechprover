import argparse
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

# Standard library only: the Harbor agent, the local runner and the RL environment all import this module.

BUDGET = 32
MAX_OBSERVATION_CHARS = 20_000
MAX_FORMAT_ERRORS = 3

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
        "You reconstruct a reaction mechanism without access to the executor: you cannot run `umr`. The task "
        "below describes the step format of `umr step`. Write the complete route from the starting inventory "
        "to the recorded product and submit it once with submit_route; each step takes the options of "
        "`umr step`. The grader replays the submitted route and scores it as the task describes."
    ),
}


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


def command_argv(name: str, arguments: dict) -> list[str]:
    """A umr_* tool call -> the full `umr` argument list."""
    if name == "umr_step":
        return ["step", *step_argv(arguments)]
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


class ContextExceeded(Exception):
    """Raised by a completer when the conversation no longer fits the model's context."""


Complete = Callable[[list[dict], list[dict]], Awaitable[Completion]]
Execute = Callable[[list[str]], Awaitable[str]]
Submit = Callable[[list[list[str]]], Awaitable[str]]


@dataclass
class Turn:
    completion: Completion
    calls: list[tuple[ToolCall, dict | None, str]]  # (call, parsed arguments, observation)
    hint: str | None = None  # reminder sent after a turn without a tool call


@dataclass
class Episode:
    mode: str
    messages: list[dict]
    turns: list[Turn] = field(default_factory=list)
    n_calls: int = 0
    stop_reason: str = ""

    def usage(self) -> dict[str, float]:
        keys = ("prompt_tokens", "completion_tokens", "cached_tokens", "cost_usd")
        return {k: sum(t.completion.usage.get(k) or 0 for t in self.turns) for k in keys}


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


async def run_episode(instruction: str, complete: Complete, *, mode: Literal["umr", "direct"],
                      execute: Execute | None = None, submit: Submit | None = None,
                      budget: int = BUDGET, max_turns: int | None = None) -> Episode:
    """One episode of the UMR or direct harness; the backend decides where `umr` runs."""
    tools = UMR_TOOLS if mode == "umr" else DIRECT_TOOLS
    episode = Episode(mode, [{"role": "system", "content": SYSTEM_PROMPTS[mode].format(budget=budget)},
                             {"role": "user", "content": instruction}])
    max_turns = max_turns or (budget + MAX_FORMAT_ERRORS if mode == "umr" else MAX_FORMAT_ERRORS)
    format_errors = 0
    while len(episode.turns) < max_turns:
        try:
            completion = await complete(episode.messages, tools)
        except ContextExceeded:
            episode.stop_reason = "context_exceeded"
            return episode
        episode.messages.append(assistant_message(completion))
        turn = Turn(completion, [])
        episode.turns.append(turn)
        if not completion.tool_calls:
            format_errors += 1
            if format_errors >= MAX_FORMAT_ERRORS:
                episode.stop_reason = "no_tool_call"
                return episode
            end = "finish" if mode == "umr" else "submit_route"
            turn.hint = (f"Your response reached the token limit before a tool call. Respond with a tool call; "
                         f"call {end} to end." if completion.finish_reason == "length"
                         else f"Respond with a tool call; call {end} to end.")
            episode.messages.append({"role": "user", "content": turn.hint})
            continue
        format_errors = 0
        stop = None
        for call in completion.tool_calls:
            arguments, text = None, None
            try:
                arguments = parse_arguments(call)
                if call.name == "finish" and mode == "umr":
                    stop, text = "finish", "Episode finished."
                elif call.name == "submit_route" and mode == "direct":
                    steps = arguments.get("steps")
                    if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
                        raise ValueError("steps must be a list of step objects")
                    text = await submit([step_argv(s) for s in steps])
                    stop = "submitted"
                elif call.name in {t["function"]["name"] for t in tools}:
                    if stop or episode.n_calls >= budget:
                        text = "Not run: the episode already ended." if stop else f"Not run: the budget of {budget} umr calls is used up."
                    else:
                        argv = command_argv(call.name, arguments)
                        episode.n_calls += 1
                        text = await execute(argv)
                else:
                    raise ValueError(f"unknown tool {call.name}")
            except (ValueError, json.JSONDecodeError) as exc:
                if mode == "umr" and call.name.startswith("umr_"):
                    episode.n_calls += 1  # malformed calls count against the budget, so they cannot loop forever
                text = f"Invalid call to {call.name}: {exc}"
            turn.calls.append((call, arguments, text))
            episode.messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
        if stop:
            episode.stop_reason = stop
            return episode
        if mode == "umr" and episode.n_calls >= budget:
            episode.stop_reason = "budget"
            return episode
    episode.stop_reason = "max_turns"
    return episode
