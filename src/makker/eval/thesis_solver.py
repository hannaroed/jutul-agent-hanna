"""The solver for the project-report experiments on Makker.

Makker's own ``makker_solver`` runs one prompt per sample. The report's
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
- ``context_window`` (sample metadata or solver argument): run the agent as if
  its model had this many tokens. The agent's budget reads it (offloading and
  compaction move with it), and a request whose input the server measured above
  it is treated as rejected, the way a provider with that window would reject
  it. The summarizer then compacts and retries, as it does on a real overflow.
"""

from __future__ import annotations

import asyncio
import tempfile
import uuid
from pathlib import Path
from typing import Any

import anyio
from inspect_ai.agent import AgentState, agent_bridge
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import Generate, Solver, TaskState, solver

from makker.eval.solver import (
    _SESSION_LOCK,
    STORE_OUTPUT_DIR,
    STORE_RUNCONFIG,
    STORE_SESSION_ID,
    STORE_TRACE_DB,
    STORE_WORKSPACE,
    _bridge_model,
    _final_text,
    _golden_env,
)

STORE_TURN_REPLIES = "jutul/turn_replies"
STORE_TURN_RETRIES = "jutul/turn_retries"
STORE_WINDOW_REJECTS = "jutul/window_rejects"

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


async def _continue_turn(runner: Any) -> Any:
    """Continue a turn that raised mid-run from its last checkpoint (no new user message)."""
    return await runner._run(None, on_message=None)


def _cap_window(model: Any, window: int, store: Any) -> None:
    """Make ``model`` behave as if its provider allowed ``window`` input tokens."""
    from langchain_core.exceptions import ContextOverflowError

    base = type(model)

    class _Capped(base):  # type: ignore[misc, valid-type]
        async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
            result = await super()._agenerate(*args, **kwargs)
            for generation in result.generations:
                usage = getattr(generation.message, "usage_metadata", None) or {}
                if int(usage.get("input_tokens") or 0) > window:
                    store.set(STORE_WINDOW_REJECTS, int(store.get(STORE_WINDOW_REJECTS) or 0) + 1)
                    raise ContextOverflowError(
                        f"This model's maximum context length is {window} tokens; "
                        f"the request had {usage['input_tokens']} input tokens."
                    )
            return result

    _Capped.__name__ = f"Capped{base.__name__}"
    model.__class__ = _Capped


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
) -> list[str]:
    from makker.eval.runconfig import build_runconfig
    from makker.paths import eval_sessions_state_root, set_workspace_root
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
        import shutil

        from makker.simulators.env_setup import prepare_workspace_env
        from makker.workspace import resolve_julia_project

        julia_project = resolve_julia_project(workspace)
        if julia_project == workspace / ".makker" / "julia-env":
            golden = await asyncio.to_thread(_golden_env, adapter, simulator)
            await asyncio.to_thread(shutil.copytree, golden, julia_project, dirs_exist_ok=True)
        await asyncio.to_thread(
            prepare_workspace_env,
            adapter,
            workspace=workspace,
            julia_project=julia_project,
            sim_name=simulator,
        )
    runconfig = build_runconfig(adapter, julia_project=julia_project)
    if harness_strategies is not None:
        runconfig["harness_strategies"] = harness_strategies.to_dict()
    runconfig["context_window"] = context_window
    store.set(STORE_RUNCONFIG, runconfig)

    model = _bridge_model()
    if context_window:
        model.profile = {**(model.profile or {}), "max_input_tokens": context_window}
        _cap_window(model, context_window, store)
    host = await SessionHost.start(
        simulator=adapter,
        surface="tui",
        model=model,
        approval_mode="auto",
        workspace=workspace,
        state_root=eval_sessions_state_root(simulator),
        julia_project=julia_project,
        ephemeral_memory=True,
        prepare_env=False,
        discover=False,
        warmup=False,
        virtual_display=False,
        harness_strategies=harness_strategies,
    )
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
                result = await host.runner.run_prompt(prompt)
            except Exception as first_error:
                error: Exception | None = first_error
                for wait in TRANSIENT_WAITS if len(prompts) > 1 else ():
                    if not is_transient_error(error):
                        break
                    retries[-1] += 1
                    store.set(STORE_TURN_RETRIES, retries)
                    await asyncio.sleep(wait)
                    try:
                        result = await _continue_turn(host.runner)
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
            replies.append(_final_text(result.messages))
            store.set(STORE_TURN_REPLIES, replies)
    finally:
        with anyio.CancelScope(shield=True):
            await host.aclose()
    store.set(STORE_TURN_REPLIES, replies)
    return replies


@solver
def thesis_solver(
    simulator: str = "jutuldarcy",
    harness_strategies: Any | None = None,
    context_window: int | None = None,
) -> Solver:
    """One fresh Makker session per sample, with the report's experiment options."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        scratch = Path(tempfile.gettempdir()) / "makker-eval" / uuid.uuid4().hex[:8]
        scratch.mkdir(parents=True)
        agent_state = AgentState(messages=list(state.messages))
        async with _SESSION_LOCK, agent_bridge(agent_state):
            replies = await _run_session(
                simulator=state.metadata.get("simulator", simulator),
                prompts=[state.input_text, *state.metadata.get("turns", [])],
                needs_env=bool(state.metadata.get("needs_env", False)),
                scratch=scratch,
                store=state.store,
                fixtures=state.metadata.get("fixtures", {}),
                harness_strategies=harness_strategies,
                context_window=state.metadata.get("context_window") or context_window,
            )
        state.messages = agent_state.messages
        final = replies[-1] if replies else ""
        state.output = ModelOutput.from_content(model=get_model().name, content=final)
        return state

    return solve
