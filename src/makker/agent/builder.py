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

import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import CompositeBackend
from deepagents.middleware.summarization import SummarizationMiddleware
from langchain.agents.middleware import ModelRetryMiddleware, TodoListMiddleware

from makker.agent.added_dirs import add_dir
from makker.agent.approval import ApprovalMode, ApprovalPolicy, interrupt_on_config
from makker.agent.backend import WorkspaceCompositeBackend, WorkspaceShellBackend
from makker.agent.capabilities import (
    Capability,
    collect_prompt_fragments,
    collect_skill_dirs,
    collect_subagents,
    collect_tools,
    select_for_surface,
)
from makker.agent.masking import build_masking_middleware
from makker.agent.memory import (
    build_memory_middleware,
    ensure_memory_dir,
    make_remember_tool,
)
from makker.agent.offload import ToolResultOffloadMiddleware
from makker.agent.output_budget import OutputBudgetMiddleware
from makker.agent.prompts import assemble_session_prompt
from makker.agent.real_paths import enable_real_paths
from makker.agent.recovery import InvalidToolCallRecoveryMiddleware
from makker.agent.skills import skill_sources
from makker.agent.skills_middleware import MakkerSkillsMiddleware
from makker.agent.strategies import HarnessStrategies
from makker.agent.stream_usage import enable_summed_stream_usage
from makker.agent.tools import make_run_julia_tool, session_tools
from makker.context_budget import OUTPUT_LIMIT_KEYS, ContextBudget, context_budget
from makker.credentials import is_secret_env_var
from makker.model_settings import DEFAULT_OUTPUT, chosen_effort, effort, load_settings
from makker.models import PROVIDERS, ProviderInfo, is_ollama_cloud, provider_info, provider_of
from makker.paths import PACKAGE_ROOT, workspace_memory_dir, workspace_root
from makker.session import Session
from makker.simulators.base import SimulatorAdapter
from makker.trace import TraceRecorder
from makker.trace.schema import MODEL, model_payload

__all__ = [
    "PackageSource",
    "build_agent",
    "build_backend",
    "resolve_model",
    "resolve_package_sources",
]

# Re-exported from the light models module so importing it for these constants does
# not pull the agent stack; kept here for the existing import sites.
from makker.models import model_profile, resolve_model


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
    from makker.simulators.env_setup import resolve_env_package_sources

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
    # Built instances resolve by the provider they report, which can differ from
    # the spec prefix (AzureChatOpenAI reports "azure"), so aliases register too.
    for provider, info in PROVIDERS.items():
        for key in (provider, *info.aliases):
            register_harness_profile(key, profile)
    _provider_profiles_registered = True


# Reasoning visibility: models that can reason get it requested explicitly.
# OpenAI's recent reasoning models default to effort "none" (no reasoning at
# all) and stream nothing during the thinking phase unless a summary is
# requested; older Claude models think only when given a budget, newer ones
# think adaptively but keep it hidden unless a summary is asked for; Gemini
# thinks by default but keeps the thoughts hidden.
_OPENAI_EFFORT = "medium"
_ANTHROPIC_THINKING_BUDGET_TOKENS = 10_000
# The keyword each provider takes a chosen output limit under (``model_settings``).
_OUTPUT_LIMIT_KEY = {
    "openai": "max_tokens",
    "azure_openai": "max_tokens",
    "anthropic": "max_tokens",
    "google_genai": "max_output_tokens",
    "openrouter": "max_tokens",
}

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
    "anthropic": _PROVIDER_READ_TIMEOUT_S,
    "google_genai": _PROVIDER_READ_TIMEOUT_S,
    # ChatOpenRouter's SDK expects milliseconds, unlike the other providers.
    "openrouter": int(_PROVIDER_READ_TIMEOUT_S * 1000),
}


def _provider_timeout(provider: str) -> Any:
    """The request timeout a provider's model is built with, None for none."""
    if provider not in ("openai", "azure_openai"):
        return _PROVIDER_TIMEOUTS.get(provider)
    # The OpenAI SDK's own Timeout, as its client refuses any other (httpx's
    # included), so a host that is simply unreachable fails on connect in seconds
    # instead of waiting out the read budget. Imported here: the SDK is slow to load.
    from openai import Timeout

    return Timeout(connect=15.0, read=_PROVIDER_READ_TIMEOUT_S, write=120.0, pool=60.0)


def _rate_limited(exc: BaseException) -> bool:
    """Whether a model call failed on the provider's rate limit (HTTP 429)."""
    for error in (exc, exc.__cause__):
        if error is not None and 429 in (
            getattr(error, "status_code", None),
            getattr(error, "code", None),
        ):
            return True
    return False


# A rate limit is per minute at most providers, and OpenRouter's client does not
# retry one at all: the call is retried after 10, 20, 40 and 60 seconds before the
# turn fails on it. Other errors fail as before.
_RATE_LIMIT_RETRY = {"max_retries": 4, "initial_delay": 10.0, "backoff_factor": 2.0}


def _ollama_settings(model_id: str) -> dict[str, Any]:
    from makker import ollama_client
    from makker.models import local_context

    name = ollama_client.model_name(model_id)
    settings: dict[str, Any] = {}
    # A hosted (``:cloud``) model runs at its maximum context unless told
    # otherwise; only a local one needs a size that fits this machine's memory.
    if not is_ollama_cloud(model_id):
        settings["num_ctx"] = local_context(model_id)
    # Thinking-capable local models must have think mode requested
    # explicitly: left at the daemon default, the thinking segment is
    # dropped on the client side, so a turn the model spends entirely on
    # thinking surfaces as an empty reply with no tool calls, and the agent
    # falls silent. Requested, the thinking is separated, tool calls parse
    # reliably, and the reasoning becomes visible like the cloud providers'.
    # A chosen level is sent as the level ("none" turns thinking off).
    if ollama_client.thinks(name):
        chosen = chosen_effort(model_id)
        settings["reasoning"] = (chosen != "none" and chosen) if chosen else True
    return settings


def _openai_settings(model_id: str) -> dict[str, Any] | None:
    # The -chat hybrids reject reasoning.effort, so they are excluded by name.
    # The profile's temperature flag no longer tells them apart: newer
    # reasoning models (gpt-5.1 on) accept temperature as well.
    profile = model_profile(model_id)
    name = model_id.partition(":")[2]
    if "-chat" in name:
        return None
    major = re.match(r"^gpt-(\d+)(?:[.-]|$)", name)
    # Provider profiles lag new model releases. GPT-6+ reasoning models need
    # the Responses API for function tools, even before their profile ships.
    newer_reasoning = not profile and major is not None and int(major[1]) >= 6
    if profile.get("reasoning_output") or newer_reasoning:
        level = effort(model_id) or _OPENAI_EFFORT
        # A summary keeps the reasoning visible; with none there is nothing to show.
        reasoning = {"effort": level} if level == "none" else {"effort": level, "summary": "auto"}
        return {"reasoning": reasoning, "use_responses_api": True}
    return None


def _azure_openai_settings(model_id: str) -> dict[str, Any] | None:
    # Azure ids name a deployment, which no bundled profile knows, so the
    # profile is that of the model behind it (``models.model_profile`` maps the
    # name) and is handed to the instance, whose own lookup would come up empty.
    # Reasoning follows the OpenAI rule; the Responses API takes the deployment
    # name as the request's model, which is how Azure routes it.
    profile = model_profile(model_id)
    if not profile:
        return None
    return {"profile": profile, **(_openai_settings(model_id) or {})}


def _anthropic_settings(model_id: str) -> dict[str, Any] | None:
    profile = model_profile(model_id)
    if not profile.get("reasoning_output"):
        return None
    # The models that dropped the sampling settings (Opus 4.7 on, Sonnet 5 on,
    # Haiku 5.5, Fable) also dropped the fixed thinking budget and refuse it.
    # They think adaptively at the model's default effort, and the summary
    # keeps the thinking visible. The profile's temperature flag marks them
    # all; its effort levels miss Haiku 5.5.
    # A chosen output limit replaces the cap in ``_resolve_model_for_agent``.
    limit = load_settings(model_id).output or DEFAULT_OUTPUT["anthropic"]
    if profile.get("temperature") is False:
        settings: dict[str, Any] = {"thinking": {"type": "adaptive", "display": "summarized"}}
        if chosen := chosen_effort(model_id):
            settings["output_config"] = {"effort": chosen}
    else:
        # The budget must stay under the output limit it spends from.
        budget = min(_ANTHROPIC_THINKING_BUDGET_TOKENS, limit // 2)
        settings = {"thinking": {"type": "enabled", "budget_tokens": budget}}
    return {**settings, "max_tokens": DEFAULT_OUTPUT["anthropic"]}


def _google_settings(model_id: str) -> dict[str, Any] | None:
    # Gemini thinks by default (level "high" on Gemini 3+); include_thoughts
    # only makes the thinking visible. An empty profile means the model is
    # newer than the package's data, and those all think; the data marks the
    # legacy non-thinking models explicitly.
    profile = model_profile(model_id)
    if profile.get("reasoning_output") or not profile:
        settings: dict[str, Any] = {"include_thoughts": True}
        if chosen := chosen_effort(model_id):
            settings["reasoning_effort"] = chosen  # Gemini's thinking_level
        return settings
    return None


def _openrouter_settings(model_id: str) -> dict[str, Any] | None:
    from deepagents.profiles.provider import apply_provider_profile

    # We construct the model before create_deep_agent sees it, so preserve
    # the framework's provider defaults (attribution and upstream routing).
    settings = apply_provider_profile(model_id)
    if model_profile(model_id).get("reasoning_output"):
        settings["reasoning"] = {"effort": "medium", "summary": "auto"}
    return settings


# Construction-time keyword arguments per provider, applied when a model spec
# string is resolved for the agent. The resolution loop is provider-agnostic:
# adding a provider is one entry here, providers without an entry (and any
# model whose resolver declines or fails) pass through as plain spec strings.
# Neither the agent framework nor langchain offers a cross-provider request
# shape for reasoning, so this registry is where the per-provider shapes live.
_MODEL_SETTINGS: dict[str, Callable[[str], dict[str, Any] | None]] = {
    "ollama": _ollama_settings,
    "openai": _openai_settings,
    "azure_openai": _azure_openai_settings,
    "anthropic": _anthropic_settings,
    "google_genai": _google_settings,
    "openrouter": _openrouter_settings,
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
    timeout here (``_provider_timeout``), which is the only place it can be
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
    if (info := provider_info(model)) is not None and info.base_url:
        return _endpoint_model(model, info)
    settings = _MODEL_SETTINGS.get(provider)
    if settings is None:
        return model
    try:
        kwargs = dict(settings(model) or {})
        output = load_settings(model).output
        if output and provider in _OUTPUT_LIMIT_KEY:
            kwargs[_OUTPUT_LIMIT_KEY[provider]] = output
        timeout = _provider_timeout(provider)
        if timeout is not None:
            kwargs.setdefault("timeout", timeout)
        if kwargs:
            if provider == "openrouter":
                from makker.agent.openrouter import ChatOpenRouterWithToolImages

                instance = ChatOpenRouterWithToolImages(model=model.partition(":")[2], **kwargs)
            elif provider == "ollama":
                from makker.agent.ollama import ChatOllamaParallelTools

                instance = ChatOllamaParallelTools(model=model.partition(":")[2], **kwargs)
            else:
                from langchain.chat_models import init_chat_model

                instance = init_chat_model(model, **kwargs)
            return instance
    except Exception:
        pass  # no key yet, unknown model, or offline: run with the plain spec
    return model


def chat_model(model_id: str) -> Any:
    """The chat model a session builds for ``model_id``, for a call outside the agent."""
    model = _resolve_model_for_agent(model_id)
    if isinstance(model, str):
        from langchain.chat_models import init_chat_model

        model = init_chat_model(model)
    return model


def _endpoint_model(model_id: str, info: ProviderInfo) -> Any:
    """The chat model for an OpenAI-compatible endpoint the user configured, with
    what is known of the model (its limits, whether it takes images) as its profile."""
    from makker.agent.openai_compatible import ChatOpenAICompatible

    settings: dict[str, Any] = {}
    if profile := model_profile(model_id):
        settings["profile"] = profile
    if output := load_settings(model_id).output:
        settings["max_tokens"] = output
    return ChatOpenAICompatible(
        model=model_id.partition(":")[2],
        base_url=info.base_url,
        # The client needs a key even for a server that takes none.
        api_key=os.environ.get(info.key_env_var or "") or "none",
        timeout=_provider_timeout("openai"),
        stream_usage=True,
        **settings,
    )


def _fit_to_budget(model: Any, budget: ContextBudget) -> None:
    """Put the session's window into the model's profile, and its output limit
    within the budget's reserve.

    deepagents' stock summarizer sizes its trigger from
    ``model.profile['max_input_tokens']``. Ollama ships no profile, and a model
    newer than the provider's data has none either, so the summarizer would
    otherwise fall back to a fixed size unrelated to the real window. The
    summarizer also keeps the model's output limit free of the window, so a limit
    above the reserve is lowered to it, and a fixed thinking budget, which spends
    from that limit, to half of it. Best-effort: a model whose attributes can't be
    set keeps its own.
    """
    try:
        current = getattr(model, "profile", None)
        profile = dict(current) if isinstance(current, dict) else {}
        profile["max_input_tokens"] = budget.window
        model.profile = profile
        reserve = budget.output_reserve
        for key in OUTPUT_LIMIT_KEYS:
            limit = getattr(model, key, None)
            if isinstance(limit, int) and not isinstance(limit, bool) and limit > reserve:
                setattr(model, key, reserve)
        thinking = getattr(model, "thinking", None)
        if isinstance(thinking, dict) and thinking.get("budget_tokens", 0) >= reserve > 0:
            model.thinking = {**thinking, "budget_tokens": reserve // 2}
    except Exception:
        pass


# Model attributes worth recording with the model in the trace: the reasoning and
# output settings each provider is built with, and a local model's context size.
_RECORDED_SETTINGS = (
    "reasoning",
    "reasoning_effort",
    "effort",
    "thinking",
    "include_thoughts",
    "thinking_level",
    "thinking_budget",
    "output_config",
    "num_ctx",
    "max_tokens",
    "max_output_tokens",
)


def _recorded_settings(model: Any) -> dict[str, Any]:
    """The settings ``model`` was built with that are set and plain data."""
    settings = {}
    for key in _RECORDED_SETTINGS:
        value = getattr(model, key, None)
        if value is None:
            continue
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        settings[key] = value
    return settings


def _summarizer(
    model: Any, backend: Any, budget: ContextBudget, trigger_tokens: int | None = None
) -> Any:
    """deepagents' summarizer, compacting at the budget's ``compact_at``.

    ``trigger_tokens`` compacts at that size instead (a report condition that
    summarises early); the kept tail is then sized to the trigger, not the window.
    """
    at = trigger_tokens or budget.compact_at
    keep = ("tokens", (trigger_tokens // 10) if trigger_tokens else budget.window // 10)
    return SummarizationMiddleware(
        model=model,
        backend=backend,
        trigger=("tokens", at),
        keep=keep,
        trim_tokens_to_summarize=None,
        truncate_args_settings={"trigger": ("tokens", at), "keep": keep},
    )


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


# Extra folders the agent must not change, separated by ``os.pathsep``; an eval run
# sets it to the repository that holds the benchmark and the analysis.
READONLY_ROOTS_ENV = "MAKKER_READONLY_ROOTS"


def _readonly_roots(package_sources: Sequence[PackageSource] | None) -> tuple[Path, ...]:
    """The depot, Makker's own installed files (its prompts and built-in skills,
    which an agent once overwrote and deleted mid-run), and ``READONLY_ROOTS_ENV``."""
    extra = [Path(p) for p in os.environ.get(READONLY_ROOTS_ENV, "").split(os.pathsep) if p]
    roots = {*_depot_readonly_roots(package_sources), PACKAGE_ROOT, *extra}
    return tuple(sorted(Path(r).resolve() for r in roots))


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
    backend = WorkspaceCompositeBackend(
        default=WorkspaceShellBackend(
            root_dir=ws,
            virtual_mode=False,
            # The user's environment, minus its credentials: a command like
            # `env` would otherwise print them into the trace.
            env={k: v for k, v in os.environ.items() if not is_secret_env_var(k)},
            readonly_roots=_readonly_roots(package_sources),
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


# Skills only a report condition loads (HarnessStrategies.output_skill).
CONDITION_SKILLS_DIR = Path(__file__).parent / "condition_skills"

# The H0 harness's whole prompt: no simulator guidance, skills or workflow.
MINIMAL_SYSTEM_PROMPT = (
    "You are an assistant with a persistent Julia session. Run Julia code with "
    "the run_julia tool; variables and loaded packages persist between calls. "
    "Answer the user's question."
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


def _build_minimal_agent(
    session: Session, model: Any, checkpointer: Any | None, strategies: HarnessStrategies
) -> Any:
    """The H0 harness: the model, one run_julia tool and a generic prompt.

    No filesystem tools, skills, subagents, planning, memory, offloading,
    summarisation or recovery: only the trace recorder, so the run is measured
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


def _build_orchestrator(
    session: Session,
    *,
    model: Any | None,
    checkpointer: Any | None,
    strategies: HarnessStrategies,
    **kwargs: Any,
) -> tuple[Any, CompositeBackend]:
    """The per-question sub-agent conditions (``H1-sub``, ``H1-map-sub``).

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
        harness_strategies=replace(strategies, subagent_per_question=False),
        **kwargs,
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
    approval_mode: ApprovalPolicy | ApprovalMode | str | None = None,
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
    override what the session was created with. ``approval_mode`` is a mode, or
    the session's live :class:`ApprovalPolicy` when a front end changes it later.
    """
    if surface is None:
        surface = session.surface
    # Switches for the report's controlled comparisons; the default is the stock harness.
    strategies = harness_strategies or HarnessStrategies()
    if strategies.subagent_per_question:
        return _build_orchestrator(
            session,
            model=model,
            checkpointer=checkpointer,
            strategies=strategies,
            approval_mode=approval_mode,
            package_sources=package_sources,
            added_dirs=added_dirs,
            surface=surface,
            extensions=extensions,
        )

    register_provider_profiles()
    # The file tools run on real paths: stop deepagents' path validation from
    # rooting a relative path at "/" or rejecting a Windows ``C:\\...`` path.
    enable_real_paths()
    # Record a streamed reply's cache reads and thinking tokens (see stream_usage).
    enable_summed_stream_usage()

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
        *session_tools(session, surface=surface, julia_timeout_s=strategies.julia_timeout_s),
        make_remember_tool(memory_dir),
        *collect_tools(active, session),
    ]
    policy = (
        approval_mode
        if isinstance(approval_mode, ApprovalPolicy)
        else ApprovalPolicy(approval_mode)
    )
    subagents = [
        factory(session) for factory in session.simulator.subagent_factories
    ] + collect_subagents(active, session)
    skills = skill_sources(
        session.simulator, extensions=collect_skill_dirs(active), user_skills=session.user_skills
    )
    model_spec = resolve_model(model)
    resolved_model = _resolve_model_for_agent(model_spec)
    built = None if isinstance(resolved_model, str) else resolved_model
    model_id = model_spec if isinstance(model_spec, str) else None
    budget = context_budget(model_id, built)
    if built is not None:
        _fit_to_budget(built, budget)
    session.context_budget = budget
    if strategies.minimal:
        return _build_minimal_agent(session, resolved_model, checkpointer, strategies), backend
    if strategies.describe_output:
        from makker.eval.data_map import make_describe_output_tool

        tools.append(make_describe_output_tool(session))
    if strategies.output_skill:
        skills.append((str(CONDITION_SKILLS_DIR), "Benchmark condition"))
    session.trace.append(
        MODEL,
        model_payload(
            model=model_id or type(built).__name__,
            window=budget.window,
            window_source=budget.source,
            compact_at=budget.compact_at,
            offload_at=budget.offload_at,
            settings=_recorded_settings(built),
        ),
    )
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
        interrupt_on=interrupt_on_config(policy),
        # Auto-compaction is deepagents' stock SummarizationMiddleware (installed
        # by create_deep_agent); its trigger is sized from the model profile,
        # which _fit_to_budget points at the real loaded window. The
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
                # Takes the stock skills middleware's slot (see skills_middleware).
                MakkerSkillsMiddleware(backend=backend, sources=skills),
                build_memory_middleware(backend, memory_dir),
                # Report conditions: early masking (re-added; Makker no longer masks)
                # and an output budget on run_julia. Both are off by default.
                build_masking_middleware(
                    strategies.mask_trigger_tokens,
                    strategies.mask_keep,
                    session.output_dir / "cleared_outputs" if strategies.mask_recoverable else None,
                )
                if strategies.mask_trigger_tokens
                else None,
                OutputBudgetMiddleware(strategies.output_budget_chars)
                if strategies.output_budget_chars
                else None,
                ToolResultOffloadMiddleware(budget, backend, session.trace),
                # Replaces deepagents' own summarizer (same name), sized from the
                # budget instead of from fractions of the profile it reads itself.
                _summarizer(built, backend, budget, strategies.summary_trigger_tokens)
                if built is not None
                else None,
                # Before the recorder in the list so its after_model hook runs
                # after the recorder's (after_model composes in reverse): the
                # model call is traced before a recovery jump re-enters the model.
                InvalidToolCallRecoveryMiddleware(),
                # The skills index joins the prompt after this middleware runs; the
                # recorder adds it the same way to measure the request as sent.
                TraceRecorder(
                    session.trace,
                    finish_request=MakkerSkillsMiddleware(
                        backend=backend, sources=skills
                    ).modify_request,
                ),
                # Innermost, so the recorder sees one call however often it is tried.
                ModelRetryMiddleware(
                    retry_on=_rate_limited, on_failure="error", **_RATE_LIMIT_RETRY
                ),
            )
            if m is not None
        ],
        checkpointer=checkpointer,
    )
    return agent, backend
