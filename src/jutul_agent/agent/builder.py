"""Construct the Deep Agents runtime for a Session.

This module wires everything ``create_deep_agent`` needs in one place:

- ``build_backend``: the real-path CompositeBackend over the workspace
  (skills, memory, package source, and added folders all at their real paths).
- ``register_provider_profiles``: ``HarnessProfile`` registration per
  provider (disables the default general-purpose subagent; all prompt text
  lives in ``agent.prompts``).
- ``build_agent``: the entry point used by the CLI/TUI. Returns the agent
  together with its live backend, so callers can add extra folders
  mid-session (``/add-dir``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx
from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import CompositeBackend
from langchain.agents.middleware import TodoListMiddleware

from jutul_agent.agent.added_dirs import add_dir
from jutul_agent.agent.approval import ApprovalMode, interrupt_on_for_mode, parse_approval_mode
from jutul_agent.agent.backend import RecursiveGrepBackend, WorkspaceShellBackend
from jutul_agent.agent.capabilities import (
    Capability,
    collect_prompt_fragments,
    collect_skill_dirs,
    collect_subagents,
    collect_tools,
    select_for_surface,
)
from jutul_agent.agent.context_editing import build_context_editing_middleware
from jutul_agent.agent.describe_output import make_describe_output_tool
from jutul_agent.agent.memory import (
    build_memory_middleware,
    ensure_memory_dir,
    make_remember_tool,
)
from jutul_agent.agent.openai_responses import enable_reasoning_item_grouping
from jutul_agent.agent.output_budget import OutputBudgetMiddleware
from jutul_agent.agent.plot_julia import (
    make_close_plots_tool,
    make_plot_julia_tool,
    make_recapture_tool,
)
from jutul_agent.agent.prompts import assemble_session_prompt
from jutul_agent.agent.recovery import InvalidToolCallRecoveryMiddleware
from jutul_agent.agent.strategies import HarnessStrategies
from jutul_agent.agent.tools import (
    make_record_attempt_tool,
    make_reset_julia_tool,
    make_run_julia_tool,
    make_write_report_tool,
)
from jutul_agent.agent.windows_paths import enable_windows_real_paths
from jutul_agent.models import PROVIDERS, provider_of
from jutul_agent.paths import SHARED_SKILLS_DIR, workspace_memory_dir, workspace_root
from jutul_agent.session import Session
from jutul_agent.simulators.base import SimulatorAdapter
from jutul_agent.trace import TraceRecorder

__all__ = [
    "PackageSource",
    "build_agent",
    "build_backend",
    "resolve_model",
    "resolve_package_sources",
]

# Re-exported from the light models module so importing it for these constants does
# not pull the agent stack; kept here for the existing import sites.
from jutul_agent.models import model_profile, resolve_model


@dataclass(frozen=True)
class PackageSource:
    """An installed Julia package's real source dir and write policy.

    Records where a package the active environment resolves lives on disk
    (found with ``pkgdir``) and whether the agent may write there. ``writable``
    is set only for a ``Pkg.develop`` checkout; a registry install in the shared
    depot stays read-only, and ``build_backend`` uses the read-only ones to
    guard depot writes.
    """

    name: str
    path: Path
    writable: bool = False


def resolve_package_sources(julia_project: Path) -> list[PackageSource]:
    """The env's package source dirs as ``PackageSource``s, read-only by default.

    One fast, no-compile Julia call (``Pkg.dependencies``); a ``Pkg.develop``
    checkout is writable, a registry install is not. Returns ``[]`` on an
    unresolved manifest. Shared by every interface so the read-only depot guard and
    the simulator source-path prompt note are derived the same way everywhere; run
    it off the event loop (``asyncio.to_thread``)."""
    from jutul_agent.simulators.env_setup import resolve_env_package_sources

    env = resolve_env_package_sources(julia_project)
    return [
        PackageSource(name=name, path=path, writable=is_dev)
        for name, (path, is_dev) in sorted(env.items())
    ]


_provider_profiles_registered = False


def register_provider_profiles() -> None:
    """Register the base HarnessProfile for every provider, once per process.

    deepagents has no wildcard profile key, so the same profile is registered
    under each provider in ``models.PROVIDERS``. The profile only disables the
    stock general-purpose subagent; every prompt rule lives in
    ``agent.prompts`` so each is stated exactly once.

    Parallel tool calls are a first-class capability (the tool node runs them
    concurrently) and we do not suppress them per provider: local models emit
    clean parallel calls the vast majority of the time, and the rare malformed
    one is caught generically by ``InvalidToolCallRecoveryMiddleware`` rather
    than by crippling the capability through the prompt.
    """

    global _provider_profiles_registered
    if _provider_profiles_registered:
        return

    profile = HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
    )
    for provider in PROVIDERS:
        register_harness_profile(provider, profile)
    _provider_profiles_registered = True


# Reasoning visibility: models that can reason get it requested explicitly.
# OpenAI's recent reasoning models default to effort "none" (no reasoning at
# all) and stream nothing during the thinking phase unless a summary is
# requested; Anthropic's extended thinking is off unless a budget is given;
# Gemini thinks by default but keeps the thoughts hidden.
_OPENAI_REASONING = {"effort": "medium", "summary": "auto"}
_ANTHROPIC_THINKING_BUDGET_TOKENS = 10_000
# Thinking spends from the same output budget as the answer, so the cap must
# clear the thinking budget with room for a long reply.
_ANTHROPIC_MAX_TOKENS = 24_000

# How long a provider may go silent before the request is given up on. Left
# unset, every cloud client inherits httpx's "wait forever", so a connection
# that dies without closing (a sleeping laptop, a network that moved, a proxy
# dropping an idle stream) leaves the turn running with nothing ever arriving
# and no way out but cancelling it. While the reply streams, this bounds the
# gap *between* chunks rather than the turn: a long think or a long solve keeps
# the stream moving and is unaffected, and the client retries a request that
# never started. Local models are left alone; their client takes no such
# argument, and a stalled daemon is a different failure.
_PROVIDER_READ_TIMEOUT_S = 300.0
_PROVIDER_TIMEOUTS: dict[str, Any] = {
    # httpx's own shape, so a host that is simply unreachable fails on connect
    # in seconds instead of waiting out the read budget.
    "openai": httpx.Timeout(connect=15.0, read=_PROVIDER_READ_TIMEOUT_S, write=120.0, pool=60.0),
    "anthropic": _PROVIDER_READ_TIMEOUT_S,
    "google_genai": _PROVIDER_READ_TIMEOUT_S,
}


def _ollama_settings(model_id: str) -> dict[str, Any]:
    from jutul_agent import ollama_client

    name = ollama_client.model_name(model_id)
    settings: dict[str, Any] = {"num_ctx": ollama_client.num_ctx(name)}
    # Thinking-capable local models must have think mode requested
    # explicitly: left at the daemon default, the thinking segment is
    # dropped on the client side, so a turn the model spends entirely on
    # thinking surfaces as an empty reply with no tool calls, and the agent
    # falls silent. Requested, the thinking is separated, tool calls parse
    # reliably, and the reasoning becomes visible like the cloud providers'.
    if ollama_client.thinks(name):
        settings["reasoning"] = True
    return settings


def _openai_settings(model_id: str) -> dict[str, Any] | None:
    # Ask for token usage on streamed replies. langchain-openai requests it only
    # for OpenAI's own endpoint, so behind OPENAI_BASE_URL (vLLM, LiteLLM, a
    # university gateway) replies carried no usage_metadata and the trace got
    # no model_usage events at all.
    settings: dict[str, Any] = {"stream_usage": True}
    # The profile must also mark the temperature parameter unsupported: that
    # separates true reasoning models (which accept reasoning.effort) from
    # the -chat hybrids (which reject it).
    profile = model_profile(model_id)
    if profile.get("reasoning_output") and profile.get("temperature") is False:
        settings["reasoning"] = dict(_OPENAI_REASONING)
    return settings


def _anthropic_settings(model_id: str) -> dict[str, Any] | None:
    if model_profile(model_id).get("reasoning_output"):
        return {
            "thinking": {
                "type": "enabled",
                "budget_tokens": _ANTHROPIC_THINKING_BUDGET_TOKENS,
            },
            "max_tokens": _ANTHROPIC_MAX_TOKENS,
        }
    return None


def _google_settings(model_id: str) -> dict[str, Any] | None:
    # Gemini thinks by default (level "high" on Gemini 3+); include_thoughts
    # only makes the thinking visible. An empty profile means the model is
    # newer than the package's data, and those all think; the data marks the
    # legacy non-thinking models explicitly.
    profile = model_profile(model_id)
    if profile.get("reasoning_output") or not profile:
        return {"include_thoughts": True}
    return None


# Construction-time keyword arguments per provider, applied when a model spec
# string is resolved for the agent. The resolution loop is provider-agnostic:
# adding a provider is one entry here, providers without an entry (and any
# model whose resolver declines or fails) pass through as plain spec strings.
# Neither the agent framework nor langchain offers a cross-provider request
# shape for reasoning, so this registry is where the per-provider shapes live.
_MODEL_SETTINGS: dict[str, Callable[[str], dict[str, Any] | None]] = {
    "ollama": _ollama_settings,
    "openai": _openai_settings,
    "anthropic": _anthropic_settings,
    "google_genai": _google_settings,
}


def _resolve_model_for_agent(model: Any) -> Any:
    """A pre-built model instance when the model needs extra construction
    arguments, the spec string otherwise.

    Two reasons to pass an instance instead of the spec string. deepagents
    skips profile resolution for specs with more than one colon, so
    `ollama:<model>:<tag>` ids would otherwise get neither our harness
    profile nor a context setting (an instance resolves by provider). And
    models that can reason get it requested and made visible at construction
    (``_MODEL_SETTINGS``): without that the model reasons silently or, on
    recent OpenAI models, not at all. A cloud provider also gets its request
    timeout here (``_PROVIDER_TIMEOUTS``), which is the only place it can be
    set: the client is built once, inside the model, and a timeout applied
    afterwards would never reach it. That makes an instance worth building even
    for a model that wants no other argument. Everything else (unknown
    providers, models whose resolver declines, failures while probing) keeps
    the spec string so deepagents builds it exactly as before; an already-built
    model is passed through untouched.
    """
    if not isinstance(model, str):
        return model
    provider = provider_of(model)
    settings = _MODEL_SETTINGS.get(provider)
    if settings is None:
        return model
    try:
        kwargs = dict(settings(model) or {})
        timeout = _PROVIDER_TIMEOUTS.get(provider)
        if timeout is not None:
            kwargs.setdefault("timeout", timeout)
        if kwargs:
            from langchain.chat_models import init_chat_model

            instance = init_chat_model(model, **kwargs)
            _set_profile_window(instance, model)
            return instance
    except Exception:
        pass  # no key yet, unknown model, or offline: run with the plain spec
    return model


def _set_profile_window(model: Any, model_id: str) -> None:
    """Feed the real loaded window into the model's profile.

    deepagents' stock summarizer sizes its trigger from
    ``model.profile['max_input_tokens']``. Ollama ships no profile, so the
    trigger would otherwise fall back to a fixed default far larger than the
    loaded num_ctx (the local-overflow bug). Feed in the window we actually use.
    Best-effort: a model whose profile can't be set keeps its native window.
    """
    from jutul_agent.models import context_window

    window = context_window(model_id)
    if not window:
        return
    try:
        current = getattr(model, "profile", None)
        profile = dict(current) if isinstance(current, dict) else {}
        profile["max_input_tokens"] = window
        model.profile = profile
    except Exception:
        pass


def _set_summary_trigger(model: Any, trigger_tokens: int) -> None:
    """Make the stock summarizer fire at ``trigger_tokens`` (a benchmark condition).

    deepagents sizes its trigger as 0.85 of ``profile['max_input_tokens']``, so
    the profile window is set to ``trigger_tokens / 0.85``. Needs a model
    instance: a plain model string has no profile to set.
    """
    if isinstance(model, str):
        raise ValueError("summary_trigger_tokens needs a model instance, not a model string")
    current = getattr(model, "profile", None)
    profile = dict(current) if isinstance(current, dict) else {}
    profile["max_input_tokens"] = round(trigger_tokens / 0.85)
    model.profile = profile


def _primary_source_path(
    adapter: SimulatorAdapter,
    package_sources: Sequence[PackageSource] | None,
) -> Path | None:
    """The simulator's primary-package source dir from the resolved sources, if any.

    Lets the system prompt hand the agent that path directly so it needn't run
    ``using <Sim>; pkgdir(<Sim>)`` (loading the package just to find a known path).
    ``None`` when sources weren't resolved, so the prompt falls back to ``pkgdir``.
    """
    name = adapter.primary_package
    return next((src.path for src in package_sources or () if src.name == name), None)


def _depot_readonly_roots(
    package_sources: Sequence[PackageSource] | None,
) -> tuple[Path, ...]:
    """Real directories the agent must not write into: the shared Julia depot.

    Registry package source (``writable=False``) lives under a depot
    ``.../packages/`` directory that is shared across projects; editing it would
    corrupt other projects, so writes there are refused. We guard the whole
    ``packages`` ancestor (so a package the agent ``Pkg.add``s mid-session is
    covered too), and never a ``Pkg.develop`` checkout, which lives outside the
    depot and stays writable. Reads/greps are unaffected.
    """
    roots: set[Path] = set()
    for src in package_sources or ():
        if src.writable:
            continue
        path = Path(src.path).resolve()
        depot_packages = next((p for p in (path, *path.parents) if p.name == "packages"), path)
        roots.add(depot_packages)
    return tuple(sorted(roots))


def build_backend(
    *,
    workspace: Path | None = None,
    package_sources: Sequence[PackageSource] | None = None,
    added_dirs: Sequence[str | Path] | None = None,
    artifacts_root: str | Path | None = None,
) -> CompositeBackend:
    """The agent's filesystem: one real-path backend over the workspace.

    The workspace is rooted at ``workspace`` (defaults to ``workspace_root()``)
    and runs in real-path mode, so a relative path resolves against it and an
    absolute path as itself, the same file the shell and the Julia REPL see.
    Package source, skills, memory, and added folders are all read and written
    at their real paths through this backend.
    Writes into the shared Julia depot (registry ``package_sources``) are refused
    so the agent can study installed source but not corrupt it. ``added_dirs``
    are validated and recorded (see ``agent.added_dirs``), and the agent uses their
    real paths. The composite wrapper carries the recursive-grep fix and an (empty)
    route table the live session can still extend.
    """

    ws = workspace or workspace_root()
    backend = RecursiveGrepBackend(
        default=WorkspaceShellBackend(
            root_dir=ws,
            virtual_mode=False,
            inherit_env=True,
            readonly_roots=_depot_readonly_roots(package_sources),
        ),
        routes={},
        # Where the framework writes offloaded artifacts (evicted tool results,
        # summarized conversation history). On a real-path backend the default
        # "/" would resolve to the filesystem root, so these writes need a real
        # writable directory; build_agent points it at the session state dir.
        artifacts_root=str(artifacts_root) if artifacts_root is not None else "/",
    )
    for raw in added_dirs or ():
        add_dir(backend, raw, workspace=ws)
    return backend


def skill_sources(adapter: SimulatorAdapter) -> list[str | tuple[str, str]]:
    """Skill sources for ``SkillsMiddleware``: the real skill directories.

    Bundled skills ship with the package (so they resolve at a real path even
    from a pip install, no repo checkout needed). The middleware reads their
    ``SKILL.md`` through the real-path backend. Labels are explicit. This is the
    seam for user/project skills later (append their real dirs, last wins).
    """

    sources: list[str | tuple[str, str]] = []
    if SHARED_SKILLS_DIR.exists():
        sources.append((str(SHARED_SKILLS_DIR), "Built-in"))
    if adapter.skills_dir.exists():
        sources.append((str(adapter.skills_dir), adapter.display_name))
    return sources


# Skills only a benchmark condition loads (HarnessStrategies.output_skill).
CONDITION_SKILLS_DIR = Path(__file__).parent / "condition_skills"

# The H0 harness's whole prompt: no simulator guidance, skills or workflow.
MINIMAL_SYSTEM_PROMPT = (
    "You are an assistant with a persistent Julia session. Run Julia code with "
    "the run_julia tool; variables and loaded packages persist between calls. "
    "Answer the user's question."
)


def _build_minimal_agent(
    session: Session, model: Any, checkpointer: Any | None, strategies: HarnessStrategies
) -> Any:
    """The H0 harness: the model, one run_julia tool and a generic prompt.

    No filesystem tools, skills, subagents, planning, memory, clearing,
    summarization or recovery: only the trace recorder, so the run is measured
    the same way as every other condition.
    """
    from langchain.agents import create_agent

    return create_agent(
        model=model,
        tools=[make_run_julia_tool(session, timeout_s=strategies.julia_timeout_s)],
        system_prompt=MINIMAL_SYSTEM_PROMPT,
        middleware=[TraceRecorder(session.trace)],
        checkpointer=checkpointer,
    )


ORCHESTRATOR_SYSTEM_PROMPT = (
    "You coordinate an analysis of saved simulation output, but you cannot run "
    "any code yourself. For every question from the user, call the `task` tool "
    "with subagent_type `analyst`. The analyst is a separate agent that starts "
    "with an empty context each time, has the full set of Julia and file tools, "
    "and shares one persistent Julia session with every earlier analyst: data "
    "and variables loaded for earlier questions are still there, but it does not "
    "remember the conversation. In the task description, give the user's "
    "question word for word, including the required answer format, and add any "
    "earlier results or definitions from this conversation that the question "
    "depends on (for example a scenario or well identified in an earlier "
    "answer). Call the analyst once per question, and again only if it returned "
    "no answer. Then answer the user with the analyst's result, keeping its "
    "final JSON answer line exactly as given. Do not compute or change any "
    "numbers yourself."
)

ANALYST_DESCRIPTION = (
    "A full analysis agent with run_julia, file tools and skills, working in the "
    "shared persistent Julia session. Give it one question per call."
)

ANALYST_TASK_DESCRIPTION = (
    "Hand one question to the analyst, a fresh agent with an empty context, the "
    "full Julia toolset and the shared persistent Julia session. It returns its "
    "final reply, which ends with the JSON answer line."
)


def _build_orchestrator(
    session: Session,
    *,
    model: Any | None,
    checkpointer: Any | None,
    approval_mode: ApprovalMode | str | None,
    package_sources: Sequence[PackageSource] | None,
    added_dirs: Sequence[str | Path] | None,
    surface: str | None,
    extensions: Sequence[Capability],
    strategies: HarnessStrategies,
) -> tuple[Any, CompositeBackend]:
    """The per-question sub-agent condition (``H1-sub``, ``H1-map-sub``).

    The analyst is the agent the other switches describe, built without a
    checkpointer so every ``task`` call starts from an empty context. It shares
    ``session``, and with it the one persistent Julia session and trace. The
    orchestrator has only the ``task`` tool, so all Julia work happens in fresh
    contexts and only the analyst's final reply enters the orchestrator's.
    """
    from deepagents.middleware.subagents import SubAgentMiddleware
    from langchain.agents import create_agent

    analyst, backend = build_agent(
        session,
        model=model,
        checkpointer=None,
        approval_mode=approval_mode,
        package_sources=package_sources,
        added_dirs=added_dirs,
        surface=surface,
        extensions=extensions,
        harness_strategies=replace(strategies, subagent_per_question=False),
    )
    orchestrator = create_agent(
        model=_resolve_model_for_agent(resolve_model(model)),
        tools=[],
        system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
        middleware=[
            SubAgentMiddleware(
                backend=backend,
                subagents=[
                    {"name": "analyst", "description": ANALYST_DESCRIPTION, "runnable": analyst}
                ],
                task_description=ANALYST_TASK_DESCRIPTION,
            ),
            InvalidToolCallRecoveryMiddleware(),
            TraceRecorder(session.trace),
        ],
        checkpointer=checkpointer,
    )
    return orchestrator.with_config({"recursion_limit": 9_999}), backend


def build_agent(
    session: Session,
    *,
    model: Any | None = None,
    checkpointer: Any | None = None,
    approval_mode: ApprovalMode | str | None = None,
    package_sources: Sequence[PackageSource] | None = None,
    added_dirs: Sequence[str | Path] | None = None,
    surface: str | None = None,
    extensions: Sequence[Capability] = (),
    harness_strategies: HarnessStrategies | None = None,
) -> tuple[Any, CompositeBackend]:
    """Build the session agent and return it with its live ``CompositeBackend``.

    The backend is returned alongside the agent because it's the same object the
    filesystem middleware uses: callers keep it to add more folders mid-session
    (the TUI ``/add-dir`` command), and a route added to it is visible to the
    agent's next tool call. Callers that don't need it just ignore the second
    element.

    ``surface`` defaults to ``session.surface``; pass it explicitly only to
    override what the session was created with.

    ``harness_strategies`` switches parts of the harness off for controlled
    comparisons; the default is the stock harness.
    """
    if surface is None:
        surface = session.surface
    strategies = harness_strategies or HarnessStrategies()
    if strategies.subagent_per_question:
        return _build_orchestrator(
            session,
            model=model,
            checkpointer=checkpointer,
            approval_mode=approval_mode,
            package_sources=package_sources,
            added_dirs=added_dirs,
            surface=surface,
            extensions=extensions,
            strategies=strategies,
        )

    register_provider_profiles()
    # The file tools run on real paths; on Windows, let deepagents' path validation
    # accept real ``C:\\...`` paths instead of rejecting them as "not virtual".
    enable_windows_real_paths()
    # Keep every reasoning item langchain-openai replays addressable, so the API
    # never rejects a turn that emitted two of them (see agent.openai_responses).
    enable_reasoning_item_grouping()

    memory_dir = ensure_memory_dir(session.memory_dir(workspace_memory=workspace_memory_dir()))
    backend = build_backend(
        package_sources=package_sources,
        added_dirs=added_dirs,
        artifacts_root=session.state_dir,
    )

    # Compose the agent from layers: base tools/skills, the simulator, and any
    # extension capabilities that apply to this surface (see agent.capabilities).
    active = select_for_surface(list(extensions), surface)

    tools = [
        make_run_julia_tool(session, timeout_s=strategies.julia_timeout_s),
        make_reset_julia_tool(session),
        make_plot_julia_tool(session, surface=surface),
        make_recapture_tool(session, surface=surface),
        make_close_plots_tool(session, surface=surface),
        make_record_attempt_tool(session),
        make_write_report_tool(session, surface=surface),
        make_remember_tool(memory_dir),
        *collect_tools(active, session),
    ]
    mode = (
        approval_mode
        if isinstance(approval_mode, ApprovalMode)
        else parse_approval_mode(approval_mode)
    )
    subagents = [
        factory(session) for factory in session.simulator.subagent_factories
    ] + collect_subagents(active, session)
    skills = skill_sources(session.simulator) + collect_skill_dirs(active)
    model_spec = resolve_model(model)
    resolved_model = _resolve_model_for_agent(model_spec)
    if strategies.minimal:
        return _build_minimal_agent(session, resolved_model, checkpointer, strategies), backend
    if strategies.describe_output:
        tools.append(make_describe_output_tool(session))
    if strategies.output_skill:
        skills.append((str(CONDITION_SKILLS_DIR), "Benchmark condition"))
    if strategies.summary_trigger_tokens:
        _set_summary_trigger(resolved_model, strategies.summary_trigger_tokens)
    agent = create_deep_agent(
        model=resolved_model,
        backend=backend,
        tools=tools,
        system_prompt=assemble_session_prompt(
            session.simulator,
            open_windows=session.open_windows,
            resumed=session.resumed,
            workspace=workspace_root(),
            primary_source=_primary_source_path(session.simulator, package_sources),
            surface=surface,
            extra_fragments=collect_prompt_fragments(active),
        ),
        skills=skills,
        subagents=subagents,
        interrupt_on=interrupt_on_for_mode(mode),
        # Auto-compaction is deepagents' stock SummarizationMiddleware (installed
        # by create_deep_agent); its trigger is sized from the model profile,
        # which _set_profile_window points at the real loaded window. The
        # TraceRecorder records each compaction. Tool-result clearing is our one
        # addition: it sheds old results below the summary trigger so the
        # expensive summary call is reserved for when clearing isn't enough.
        middleware=[
            m
            for m in (
                # Opt-in since deepagents stopped installing it by default. The
                # planning it gives the model is worth its prompt cost on the
                # long multi-step runs this agent does, and the todo list is a
                # rendered surface in every front end.
                TodoListMiddleware(),
                build_memory_middleware(backend, memory_dir),
                build_context_editing_middleware(
                    model_id=model_spec if isinstance(model_spec, str) else None,
                    trigger_tokens=strategies.mask_trigger_tokens,
                    keep=strategies.mask_keep if strategies.mask_trigger_tokens else None,
                    recoverable_dir=session.output_dir / "cleared_outputs"
                    if strategies.mask_recoverable
                    else None,
                )
                if strategies.clear_tool_results
                else None,
                # Inside the stock eviction (deepagents' own middleware wraps
                # ours), so a result is cut to the budget before eviction sees it.
                OutputBudgetMiddleware(strategies.output_budget_chars)
                if strategies.output_budget_chars
                else None,
                # Before the recorder in the list so its after_model hook runs
                # after the recorder's (after_model composes in reverse): the
                # model call is traced before a recovery jump re-enters the model.
                InvalidToolCallRecoveryMiddleware(),
                TraceRecorder(session.trace),
            )
            if m is not None
        ],
        checkpointer=checkpointer,
    )
    return agent, backend
