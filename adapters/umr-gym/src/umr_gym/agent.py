import asyncio
import json
import random
import shlex
import tempfile
from pathlib import Path
from typing import Any, ClassVar

import litellm
from harbor.agents.agent_auth_resolution import ModelConnectionSpec, ProviderAccess
from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.llms.litellm_config import LITELLM_BASE_URL_OVERRIDES, litellm_api_base, litellm_credential_kwargs
from harbor.models.agent.context import AgentContext
from harbor.models.model_api_format import ModelApiFormat
from harbor.models.trajectories import (Agent, FinalMetrics, Metrics, Observation, ObservationResult, Step, ToolCall,
                                        Trajectory)
from pydantic import Field

from umr_gym.harness import (BUDGET, DIRECT_TOOLS, MAX_ROLLBACKS, UMR_TOOLS, Completion, ContextExceeded, Episode,
                             ToolUnavailable, observation, run_episode)
from umr_gym.harness import ToolCall as HarnessToolCall
from umr_gym.actions import Actions, task_text
from umr_gym.harness import action_tools

VERSION = "0.1.0"
# Long responses hit the teacher endpoint's per-user concurrency limit; back off up to a minute between tries.
MAX_RETRIES = 8
MAX_BACKOFF_SEC = 60
# Seconds for one response. LiteLLM's default of 600 cut off 32k-token responses from a loaded vLLM server (about
# 30 tokens/s per sequence at 190 sequences on four A800s, 2026-12-07), and every retry was cut off again.
REQUEST_TIMEOUT = 3600
# Errors that a retry cannot fix.
ABORT = (litellm.exceptions.AuthenticationError, litellm.exceptions.NotFoundError,
         litellm.exceptions.PermissionDeniedError, litellm.exceptions.UnsupportedParamsError)
CLOSE_THINK_NOTE = "\n\nI have thought long enough. I will now output the next tool call directly."
FORCE_CLOSE_MAX_TOKENS = 2048


def detect_repetition_loop(text: str) -> int | None:
    """Return a clean cutoff index if `text` ends in a degenerate repetition loop, else None.

    Checks both exact periodic suffixes (e.g. a 24-800 char cycle repeated >=4-5x) and a recurring
    80-char block in the recent 6000-char window. Returns the index before the repeated tail so
    forced-close thinking keeps only the non-looping reasoning prefix.
    """
    n = len(text)
    if n < 1024:
        return None
    tail = text[-6000:]
    tlen = len(tail)
    offset = n - tlen

    # 1. Exact periodic suffix loop
    for p in range(24, min(801, tlen // 4 + 1)):
        reps = 5 if p < 100 else 4
        if tlen < p * reps:
            continue
        unit = tail[-p:]
        stripped = unit.strip()
        if len(stripped) < 20 or len(set(stripped)) < 6:
            continue
        if all(tail[tlen - (k + 1) * p : tlen - k * p] == unit for k in range(1, reps)):
            # Walk back to the earliest contiguous repeat so we keep one copy and drop the loop.
            k = reps
            while tlen >= (k + 1) * p and tail[tlen - (k + 1) * p : tlen - k * p] == unit:
                k += 1
            return offset + tlen - (k - 1) * p

    # 2. Recurring 80-char chunk in recent window (catches near-periodic anxiety loops)
    chunk = tail[-80:]
    if len(chunk.strip()) >= 40 and len(set(chunk)) >= 10 and tail.count(chunk) >= 5:
        first = tail.find(chunk)
        return offset + first + 80

    return None


def _merge_usage(u1: dict[str, Any], u2: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in ("prompt_tokens", "completion_tokens", "cached_tokens"):
        out[k] = (u1.get(k) or 0) + (u2.get(k) or 0)
    c1, c2 = u1.get("cost_usd"), u2.get("cost_usd")
    out["cost_usd"] = (c1 or 0) + (c2 or 0) if (c1 is not None or c2 is not None) else None
    return out


def _usage_dict(response, fallback_completion_tokens: int = 0) -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": fallback_completion_tokens, "cached_tokens": 0, "cost_usd": None}
    details = getattr(usage, "prompt_tokens_details", None)
    try:
        cost = litellm.completion_cost(completion_response=response)
    except Exception:
        cost = None
    return {"prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or fallback_completion_tokens,
            "cached_tokens": getattr(details, "cached_tokens", None) or 0, "cost_usd": cost}


async def _stream_once(kwargs: dict[str, Any], *, loop_detect: bool):
    """Stream one completion; abort early with finish_reason='loop_detected' if reasoning loops."""
    stream_kwargs = {**kwargs, "stream": True, "stream_options": {"include_usage": True}}
    stream = await litellm.acompletion(**stream_kwargs)
    r_parts: list[str] = []
    c_parts: list[str] = []
    tc_map: dict[int, dict[str, str]] = {}
    finish_reason: str | None = None
    last_usage_chunk = None
    r_len = 0
    next_check = 1024
    loop_cutoff: int | None = None

    try:
        async for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                last_usage_chunk = chunk
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            ch = choices[0]
            if getattr(ch, "finish_reason", None):
                finish_reason = ch.finish_reason
            delta = ch.delta
            rc = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if rc:
                r_parts.append(rc)
                r_len += len(rc)
                if loop_detect and r_len >= next_check:
                    next_check = r_len + 256
                    cutoff = detect_repetition_loop("".join(r_parts))
                    if cutoff is not None:
                        loop_cutoff = cutoff
                        finish_reason = "loop_detected"
                        break
            content_delta = getattr(delta, "content", None)
            if content_delta:
                c_parts.append(content_delta)
            for tc in getattr(delta, "tool_calls", None) or []:
                idx = getattr(tc, "index", 0)
                entry = tc_map.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if getattr(tc, "id", None):
                    entry["id"] = tc.id
                fn = getattr(tc, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None):
                        entry["name"] += fn.name
                    if getattr(fn, "arguments", None):
                        entry["arguments"] += fn.arguments
    finally:
        if loop_cutoff is not None:
            close = getattr(stream, "aclose", None)
            if close:
                try:
                    await close()
                except Exception:
                    pass

    reasoning = "".join(r_parts)
    if loop_cutoff is not None:
        reasoning = reasoning[:loop_cutoff]
    content = "".join(c_parts)
    calls = [HarnessToolCall(v["id"] or f"call-{i}", v["name"], v["arguments"] or "{}")
             for i, (_, v) in enumerate(sorted(tc_map.items())) if v["name"]]
    est_tokens = max(1, (r_len + len(content)) // 4) if last_usage_chunk is None else 0
    usage = _usage_dict(last_usage_chunk, fallback_completion_tokens=est_tokens)
    return content, calls, reasoning or None, finish_reason, usage


def litellm_completer(model: str, *, api_base: str | None, credentials: dict[str, Any], temperature: float | None,
                      top_p: float | None, max_tokens: int, keep_reasoning: bool,
                      extra_body: dict[str, Any] | None = None, timeout: float = REQUEST_TIMEOUT,
                      force_close_thinking: bool = False, loop_detect: bool = False,
                      force_close_max_tokens: int = FORCE_CLOSE_MAX_TOKENS):
    """A harness completer over LiteLLM with native tool calls; extra_body passes provider options (top_k, reasoning).

    When `force_close_thinking` is True, a response cut off in thinking (`length` or `loop_detected`) without a tool
    call is not discarded: thinking is explicitly closed and continued via assistant prefill (`continue_final_message`)
    so the model immediately emits a tool call using its existing reasoning.
    """

    async def call_with_retries(kwargs: dict[str, Any], *, stream: bool):
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                if stream:
                    return await _stream_once(kwargs, loop_detect=loop_detect)
                response = await litellm.acompletion(**kwargs)
                choice = response.choices[0].message
                calls = [HarnessToolCall(c.id, c.function.name, c.function.arguments or "{}")
                         for c in choice.tool_calls or []]
                reasoning = getattr(choice, "reasoning_content", None) or getattr(choice, "reasoning", None) or None
                return (choice.content or "", calls, reasoning, response.choices[0].finish_reason, _usage_dict(response))
            except litellm.exceptions.ContextWindowExceededError as exc:
                raise ContextExceeded(str(exc)) from exc
            except ABORT:
                raise
            except Exception:
                if attempt == MAX_RETRIES:
                    raise
                await asyncio.sleep(min(2 ** attempt, MAX_BACKOFF_SEC) * random.uniform(0.5, 1.5))

    async def complete(messages: list[dict], tools: list[dict]) -> Completion:
        kwargs: dict[str, Any] = {"model": model, "messages": messages, "tools": tools, "max_tokens": max_tokens,
                                  "api_base": api_base, "num_retries": 0, "timeout": timeout, **credentials}
        if extra_body:
            kwargs["extra_body"] = dict(extra_body)
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p

        use_stream = loop_detect
        content, calls, reasoning, finish_reason, usage = await call_with_retries(kwargs, stream=use_stream)
        forced_close: str | None = None

        if force_close_thinking and not calls and finish_reason in ("length", "loop_detected") and (reasoning or content):
            forced_close = finish_reason
            base_reasoning = (reasoning or content).rstrip()
            closed_reasoning = base_reasoning + CLOSE_THINK_NOTE
            prefill_msg = {"role": "assistant", "reasoning_content": closed_reasoning, "content": ""}
            follow_extra = {**(extra_body or {}), "continue_final_message": True, "add_generation_prompt": False}
            follow_kwargs = {**kwargs, "messages": [*messages, prefill_msg], "max_tokens": force_close_max_tokens,
                             "extra_body": follow_extra}
            f_content, f_calls, _, f_finish, f_usage = await call_with_retries(follow_kwargs, stream=False)
            reasoning = closed_reasoning
            content = f_content
            calls = f_calls
            finish_reason = f_finish
            usage = _merge_usage(usage, f_usage)

        message: dict[str, Any] = {"role": "assistant", "content": content or None}
        if calls:
            message["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                                     for c in calls]
        # Reasoning models with tool calls expect their reasoning back within one task.
        if keep_reasoning and reasoning:
            message["reasoning_content"] = reasoning
        return Completion(content=content, tool_calls=calls, reasoning=reasoning, message=message,
                          finish_reason=finish_reason, usage=usage, forced_close=forced_close)

    return complete


def trajectory(episode: Episode, *, agent_name: str, model: str | None, session_id: str | None = None,
               budget: int = BUDGET) -> Trajectory:
    """ATIF trajectory of one episode."""
    steps = [Step(step_id=1, source="system", message=episode.messages[0]["content"]),
             Step(step_id=2, source="user", message=episode.messages[1]["content"])]
    for turn in episode.turns:
        if turn.prompt:
            steps.append(Step(step_id=len(steps) + 1, source="user", message=turn.prompt))
        c = turn.completion
        tool_calls = [ToolCall(tool_call_id=call.id, function_name=call.name,
                               arguments=args if args is not None else {},
                               extra=None if args is not None else {"raw_arguments": call.arguments})
                      for call, args, _ in turn.calls]
        results = [ObservationResult(source_call_id=call.id, content=text) for call, _, text in turn.calls]
        steps.append(Step(step_id=len(steps) + 1, source="agent", model_name=model, message=c.content,
                          reasoning_content=c.reasoning, tool_calls=tool_calls or None,
                          observation=Observation(results=results) if results else None,
                          metrics=Metrics(prompt_tokens=c.usage.get("prompt_tokens"),
                                          completion_tokens=c.usage.get("completion_tokens"),
                                          cached_tokens=c.usage.get("cached_tokens"), cost_usd=c.usage.get("cost_usd")),
                          extra={"finish_reason": c.finish_reason} if c.finish_reason else None))
        if turn.hint:
            steps.append(Step(step_id=len(steps) + 1, source="user", message=turn.hint))
    usage = episode.usage()
    tools = UMR_TOOLS if episode.mode == "umr" else DIRECT_TOOLS
    action_metadata = {}
    if episode.actions:
        tools = action_tools(episode.actions)
        action_metadata = {"decisions":episode.decisions, "actions":vars(episode.actions)}
    return Trajectory(
        session_id=session_id,
        agent=Agent(name=agent_name, version=VERSION, model_name=model, tool_definitions=tools),
        steps=steps,
        final_metrics=FinalMetrics(total_prompt_tokens=int(usage["prompt_tokens"]),
                                   total_completion_tokens=int(usage["completion_tokens"]),
                                   total_cached_tokens=int(usage["cached_tokens"]),
                                   total_cost_usd=usage["cost_usd"] or None, total_steps=len(steps)),
        extra={**action_metadata, "mode": episode.mode, "stop_reason": episode.stop_reason, "n_calls": episode.n_calls,
               "budget": budget, "final_answer": episode.final_answer, "rollbacks": dict(episode.rollbacks),
               "forced_closes": dict(episode.forced_closes), "tool_retries": episode.tool_retries})


def write_trajectory(path: Path, traj: Trajectory) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(traj.to_json_dict(), indent=2, ensure_ascii=False) + "\n")


class UMRAgentOptions(AgentOptions):
    action_space: str | None = None
    library: str | None = None
    skill_count: int | None = None
    budget: int = Field(default=BUDGET, description="Maximum umr calls per episode.")
    max_rollbacks: int = Field(default=MAX_ROLLBACKS, description="Consecutive re-samples of an unusable response.")
    final_answer: bool = Field(default=True, description="Ask for the complete route when the tool loop ends "
                                                         "without finish.")
    temperature: float | None = Field(default=None, description="Sampling temperature; provider default if unset.")
    top_p: float | None = Field(default=None, description="Nucleus sampling; provider default if unset.")
    max_tokens: int = Field(default=32768, description="Maximum tokens per model response, reasoning included.")
    command_timeout_sec: int = Field(default=300, description="Timeout of one umr call in the environment.")
    keep_reasoning: bool = Field(default=True, description="Send reasoning back to the model within a task.")
    # Harbor parses a JSON-looking --ak value, so `--ak 'extra_body={"top_k": 20}'` arrives as a dict.
    extra_body: dict[str, Any] | None = Field(default=None, description='Provider options, e.g. {"top_k": 20}.')


class UMRToolAgent(BaseAgent):
    """UMR harness: the model calls the `umr` subcommands as tools, and they run in the task environment."""

    MODE: ClassVar[str] = "umr"
    MODEL_CONNECTION = ModelConnectionSpec(
        base_url_destination_names={"default": None},
        base_url_overrides=LITELLM_BASE_URL_OVERRIDES,
        agent_provider_access=ProviderAccess(api_key_candidate_names=["OPENAI_API_KEY"],
                                             base_url_candidate_names=["OPENAI_BASE_URL", "OPENAI_API_BASE"]),
        supported_api_formats=[ModelApiFormat.OPENAI_CHAT_COMPLETIONS],
    )
    capabilities = AgentCapabilities(base_url=True, atif=True)
    options_model = UMRAgentOptions
    options: UMRAgentOptions

    @staticmethod
    def name() -> str:
        return "umr-tools"

    def version(self) -> str:
        return VERSION

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    def completer(self):
        if self.model_name is None:
            raise ValueError(f"{self.name()} needs a model (-m)")
        connection = self.model_connection
        return litellm_completer(
            self.model_name, api_base=litellm_api_base(connection),
            credentials=litellm_credential_kwargs(connection, explicit_env=self._extra_env),
            temperature=self.options.temperature, top_p=self.options.top_p, max_tokens=self.options.max_tokens,
            keep_reasoning=self.options.keep_reasoning,
            extra_body=self.options.extra_body)

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        timeout = self.options.command_timeout_sec

        async def execute(argv: list[str]) -> str:
            try:
                result = await environment.exec(command=shlex.join(["umr", *argv]), timeout_sec=timeout)
            except Exception as exc:  # the sandbox, not the executor, failed; the harness retries
                raise ToolUnavailable(f"{type(exc).__name__}: {exc}") from exc
            if result.return_code == 124 or "Traceback (most recent call last)" in (result.stderr or ""):
                raise ToolUnavailable(observation(result.stdout or "", result.stderr or "")[-2000:])
            return observation(result.stdout or "", result.stderr or "")

        async def submit(steps: list[list[str]]) -> str:
            with tempfile.TemporaryDirectory() as tmp:
                local = Path(tmp) / "submission.json"
                local.write_text(json.dumps({"steps": steps}))
                await environment.upload_file(local, "/tmp/umr_submission.json")
            return await execute(["submit", "/tmp/umr_submission.json"])

        actions = Actions.load(self.options.action_space, self.options.library, self.options.skill_count)
        if actions:
            instruction = task_text(instruction, "Reaction", self.options.budget)
        episode = await run_episode(instruction, self.completer(), mode=self.MODE, execute=execute, submit=submit,
                                    actions=actions,
                                    budget=self.options.budget, max_rollbacks=self.options.max_rollbacks,
                                    final_answer=self.options.final_answer)
        traj = trajectory(episode, agent_name=self.name(), model=self.model_name, session_id=self.session_id,
                          budget=self.options.budget)
        write_trajectory(self.logs_dir / "trajectory.json", traj)
        usage = episode.usage()
        context.n_input_tokens = int(usage["prompt_tokens"])
        context.n_output_tokens = int(usage["completion_tokens"])
        context.n_cache_tokens = int(usage["cached_tokens"])
        context.cost_usd = usage["cost_usd"] or None
        context.metadata = {"stop_reason": episode.stop_reason, "n_calls": episode.n_calls,
                            "final_answer": episode.final_answer, "rollbacks": dict(episode.rollbacks),
                            "n_turns": len(episode.turns), "mode": self.MODE}


class UMRDirectAgent(UMRToolAgent):
    """Direct harness: the model submits the whole route in one response, without running `umr`."""

    MODE: ClassVar[str] = "direct"

    @staticmethod
    def name() -> str:
        return "umr-direct"
