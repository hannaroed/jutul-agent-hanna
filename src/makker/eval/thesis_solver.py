"""The solver for the project-report experiments on Makker.

Makker's own ``makker_solver`` runs one prompt per sample, on the model Makker
itself builds and calls. The report's
benchmark also asks many questions in one session (a ``marathon`` of 40), turns
the data map on or off, and runs an agent as if its model had a small window.
This solver adds those three things on top of the same session bootstrap:

- ``turns`` (sample metadata): follow-up prompts asked in the same session after
  the input. Every turn's final reply is kept in the store
  (:data:`STORE_TURN_REPLIES`). A turn that hits a transient provider error (rate
  limit, timeout, dropped connection) waits and continues from its checkpoint;
  any other error ends the session with the replies it already has.
- ``harness_strategies`` (solver argument): the report's harness condition
  (:class:`makker.agent.strategies.HarnessStrategies`); ``None`` is Makker's
  stock harness.
- ``context_window`` (sample metadata or solver argument): run the agent as if a
  user had chosen this context size, as Makker's own small-window tasks do.
  Offloading and compaction move with it.

Inspect does not see the messages of a session Makker runs, so a task's
``message_limit`` is applied here (:class:`_SessionCharge`).
"""

from __future__ import annotations

import asyncio
import tempfile
import uuid
from pathlib import Path
from typing import Any

import anyio
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import LimitExceededError

from makker.agent.turns import final_assistant_text
from makker.eval.solver import (
    _CHARGE,
    _SESSION_LOCK,
    STORE_OUTPUT_DIR,
    STORE_RUNCONFIG,
    STORE_SESSION_ID,
    STORE_TRACE_DB,
    STORE_WORKSPACE,
    _copy_golden_env,
    _golden_env,
    _inspect_messages,
    _surface,
    _UsageCharge,
    _use_sample_settings,
    makker_model,
)

STORE_TURN_REPLIES = "jutul/turn_replies"
STORE_TURN_RETRIES = "jutul/turn_retries"

# Waits (seconds) before continuing a turn after a transient provider error, on
# top of Inspect's own per-request retries: about 40 minutes in all.
TRANSIENT_WAITS = (60, 120, 240, 480, 600, 900)
_TRANSIENT_NAMES = (
    "RateLimitError",
    "AttemptTimeoutError",
    "APIConnectionError",
    "APITimeoutError",
    "InternalServerError",
)


def is_transient_error(error: BaseException) -> bool:
    """A provider error worth waiting out: rate limit, timeout, 5xx, lost connection."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ in _TRANSIENT_NAMES:
            return True
        status = getattr(current, "status_code", None)
        if isinstance(status, int) and (status == 429 or status >= 500):
            return True
        current = current.__cause__ or current.__context__
    # tenacity's RetryError names the wrapped error only in its text.
    return any(f"raised {name}" in str(error) for name in _TRANSIENT_NAMES)


class _SessionCharge(_UsageCharge):
    """The usage charge, with the task's message limit checked at every model call."""

    def __init__(self, message_limit: int | None) -> None:
        super().__init__()
        self._limit = message_limit

    def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
        count = max((len(batch) for batch in messages), default=0)
        if self._limit and count >= self._limit and self.exceeded is None:
            self.exceeded = LimitExceededError("message", value=count, limit=self._limit)


async def _continue_turn(runner: Any, on_message: Any) -> Any:
    """Continue a turn that raised mid-run from its last checkpoint (no new user message)."""
    return await runner._run(None, on_message=on_message)


async def _run_session(
    *,
    simulator: str,
    prompts: list[str],
    needs_env: bool,
    scratch: Path,
    store: Any,
    fixtures: dict[str, str],
    harness_strategies: Any | None,
    context_window: int | None,
    target: str,
    message_limit: int | None,
) -> tuple[list[str], list[Any]]:
    """The replies to ``prompts``, asked in one session, and the conversation."""
    from makker.agent.skills import skill_sources
    from makker.eval.runconfig import build_runconfig
    from makker.paths import eval_sessions_state_root, set_user_config_path, set_workspace_root
    from makker.session_host import SessionHost
    from makker.simulators import registry

    adapter = registry.get(simulator)
    workspace = scratch / "workspace"
    workspace.mkdir(parents=True)
    for rel, content in fixtures.items():
        path = workspace / rel.lstrip("/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    set_workspace_root(workspace)

    julia_project = None
    if needs_env:
        from makker.simulators.env_setup import prepare_workspace_env
        from makker.workspace import resolve_julia_project

        julia_project = resolve_julia_project(workspace)
        if julia_project == workspace / ".makker" / "julia-env":
            golden = await asyncio.to_thread(_golden_env, adapter, simulator)
            await asyncio.to_thread(_copy_golden_env, golden, julia_project)
        await asyncio.to_thread(
            prepare_workspace_env,
            adapter,
            workspace=workspace,
            julia_project=julia_project,
            sim_name=simulator,
        )
    surface = _surface()
    runconfig = build_runconfig(
        adapter,
        julia_project=julia_project,
        surface=surface,
        skill_sources=skill_sources(adapter, user_skills=False),
    )
    if harness_strategies is not None:
        runconfig["harness_strategies"] = harness_strategies.to_dict()
    runconfig["context_window"] = context_window
    store.set(STORE_RUNCONFIG, runconfig)

    _use_sample_settings(scratch / "config.toml", target, context_window)
    try:
        host = await SessionHost.start(
            simulator=adapter,
            surface=surface,
            model=target,
            approval_mode="auto",
            workspace=workspace,
            state_root=eval_sessions_state_root(simulator),
            julia_project=julia_project,
            ephemeral_memory=True,
            user_skills=False,
            prepare_env=False,
            discover=False,
            warmup=False,
            virtual_display=False,
            harness_strategies=harness_strategies,
        )
    except BaseException:
        set_user_config_path(None)
        raise
    charge = _SessionCharge(message_limit)
    token = _CHARGE.set(charge)
    replies: list[str] = []
    retries: list[int] = []
    try:
        store.set(STORE_WORKSPACE, str(workspace))
        store.set(STORE_TRACE_DB, str(host.session.state_dir / "trace.sqlite"))
        store.set(STORE_SESSION_ID, host.session.session_id)
        store.set(STORE_OUTPUT_DIR, str(host.session.output_dir))
        for prompt in prompts:
            retries.append(0)
            try:
                result = await host.runner.run_prompt(prompt, on_message=charge.check)
                charge.check()
            except LimitExceededError:
                raise
            except Exception as first_error:
                error: Exception | None = first_error
                for wait in TRANSIENT_WAITS if len(prompts) > 1 else ():
                    if not is_transient_error(error):
                        break
                    retries[-1] += 1
                    store.set(STORE_TURN_RETRIES, retries)
                    await asyncio.sleep(wait)
                    try:
                        result = await _continue_turn(host.runner, charge.check)
                        error = None
                        break
                    except Exception as again:
                        error = again
                if error is not None:
                    if len(prompts) == 1:
                        raise
                    replies.append(f"[eval-error] {type(error).__name__}: {str(error)[:300]}")
                    break
            if result.interrupts:
                replies.append("[eval-error] the turn paused for tool approval in auto mode")
                break
            replies.append(final_assistant_text(result.messages).strip())
            store.set(STORE_TURN_REPLIES, replies)
        messages = await host.runner.messages()
    finally:
        _CHARGE.reset(token)
        set_user_config_path(None)
        with anyio.CancelScope(shield=True):
            await host.aclose()
    store.set(STORE_TURN_REPLIES, replies)
    return replies, messages


@solver
def thesis_solver(
    simulator: str = "jutuldarcy",
    harness_strategies: Any | None = None,
    context_window: int | None = None,
    message_limit: int | None = None,
) -> Solver:
    """One fresh Makker session per sample, with the report's experiment options."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        scratch = Path(tempfile.gettempdir()) / "makker-eval" / uuid.uuid4().hex[:8]
        scratch.mkdir(parents=True)
        target = makker_model(str(get_model()))
        if target is None:
            raise ValueError(f"Makker has no provider for {get_model()}.")
        async with _SESSION_LOCK:
            replies, messages = await _run_session(
                simulator=state.metadata.get("simulator", simulator),
                prompts=[state.input_text, *state.metadata.get("turns", [])],
                needs_env=bool(state.metadata.get("needs_env", False)),
                scratch=scratch,
                store=state.store,
                fixtures=state.metadata.get("fixtures", {}),
                harness_strategies=harness_strategies,
                context_window=state.metadata.get("context_window") or context_window,
                target=target,
                message_limit=message_limit,
            )
        state.messages = _inspect_messages(messages)
        final = replies[-1] if replies else ""
        state.output = ModelOutput.from_content(model=get_model().name, content=final)
        return state

    return solve
