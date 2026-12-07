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


def litellm_completer(model: str, *, api_base: str | None, credentials: dict[str, Any], temperature: float | None,
                      top_p: float | None, max_tokens: int, keep_reasoning: bool,
                      extra_body: dict[str, Any] | None = None, timeout: float = REQUEST_TIMEOUT):
    """A harness completer over LiteLLM with native tool calls; extra_body passes provider options (top_k, reasoning)."""

    async def complete(messages: list[dict], tools: list[dict]) -> Completion:
        kwargs: dict[str, Any] = {"model": model, "messages": messages, "tools": tools, "max_tokens": max_tokens,
                                  "api_base": api_base, "num_retries": 0, "timeout": timeout, **credentials}
        if extra_body:
            kwargs["extra_body"] = extra_body
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = await litellm.acompletion(**kwargs)
                break
            except litellm.exceptions.ContextWindowExceededError as exc:
                raise ContextExceeded(str(exc)) from exc
            except ABORT:
                raise
            except Exception:
                if attempt == MAX_RETRIES:
                    raise
                await asyncio.sleep(min(2 ** attempt, MAX_BACKOFF_SEC) * random.uniform(0.5, 1.5))
        choice = response.choices[0].message
        calls = [HarnessToolCall(c.id, c.function.name, c.function.arguments or "{}") for c in choice.tool_calls or []]
        reasoning = getattr(choice, "reasoning_content", None) or None
        message: dict[str, Any] = {"role": "assistant", "content": choice.content}
        if calls:
            message["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                                     for c in calls]
        # Reasoning models with tool calls expect their reasoning back within one task.
        if keep_reasoning and reasoning:
            message["reasoning_content"] = reasoning
        usage = response.usage
        details = getattr(usage, "prompt_tokens_details", None)
        try:
            cost = litellm.completion_cost(completion_response=response)
        except Exception:
            cost = None
        return Completion(content=choice.content or "", tool_calls=calls, reasoning=reasoning, message=message,
                          finish_reason=response.choices[0].finish_reason,
                          usage={"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                                 "cached_tokens": getattr(details, "cached_tokens", None) or 0, "cost_usd": cost})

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
    return Trajectory(
        session_id=session_id,
        agent=Agent(name=agent_name, version=VERSION, model_name=model, tool_definitions=tools),
        steps=steps,
        final_metrics=FinalMetrics(total_prompt_tokens=int(usage["prompt_tokens"]),
                                   total_completion_tokens=int(usage["completion_tokens"]),
                                   total_cached_tokens=int(usage["cached_tokens"]),
                                   total_cost_usd=usage["cost_usd"] or None, total_steps=len(steps)),
        extra={"mode": episode.mode, "stop_reason": episode.stop_reason, "n_calls": episode.n_calls,
               "budget": budget, "final_answer": episode.final_answer, "rollbacks": dict(episode.rollbacks),
               "tool_retries": episode.tool_retries})


def write_trajectory(path: Path, traj: Trajectory) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(traj.to_json_dict(), indent=2, ensure_ascii=False) + "\n")


class UMRAgentOptions(AgentOptions):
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

        episode = await run_episode(instruction, self.completer(), mode=self.MODE, execute=execute, submit=submit,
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
