"""The project report's harness conditions, built on Makker.

Each condition must assemble the agent its name describes: the tools, the
middleware and the skills. ``create_deep_agent`` is replaced by a spy so the
build is inspected without a model call.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from makker.agent.masking import build_masking_middleware
from makker.agent.output_budget import DEFAULT_BUDGET_CHARS
from makker.agent.strategies import MASK_TRIGGER_TOKENS, SUMMARY_TRIGGER_TOKENS, HarnessStrategies

CONDITIONS = [
    "H0", "H1", "H2", "H2-noskill", "H2-nobudget", "H1-map", "H1-mask", "H1-summ",
    "H1-mask-summ", "H1-map-mask", "H1-mask-ref", "H1-mask-keep8", "H1-sub", "H1-map-sub",
]  # fmt: skip


def _session(tmp_path):
    from makker.lab.fakes import FakeJulia, make_fake_adapter
    from makker.session import Session

    return Session.create(
        julia=FakeJulia(), state_root=tmp_path, simulator=make_fake_adapter(tmp_path)
    )


def _model():
    from makker.lab.fakes import make_scripted_model, scripted_final

    return make_scripted_model([scripted_final("done")])


def _built(tmp_path, monkeypatch, name: str) -> dict[str, Any]:
    """Build condition ``name``; return what create_deep_agent was given."""
    from makker.agent import builder

    seen: dict[str, Any] = {}

    def spy(**kwargs):
        seen.update(kwargs)
        return RunnableLambda(lambda x: x)

    monkeypatch.setattr(builder, "create_deep_agent", spy)
    strategies = HarnessStrategies.condition(name)
    agent, _ = builder.build_agent(
        _session(tmp_path), model=_model(), harness_strategies=strategies
    )
    seen["agent"] = agent
    return seen


def _middleware(seen) -> dict[str, Any]:
    return {type(m).__name__: m for m in seen["middleware"]}


def _tool_names(seen) -> set[str]:
    return {t.name for t in seen["tools"]}


@pytest.mark.parametrize("name", CONDITIONS)
def test_every_condition_builds(tmp_path, monkeypatch, name):
    seen = _built(tmp_path, monkeypatch, name)
    assert seen["agent"] is not None


def test_h1_is_the_stock_harness(tmp_path, monkeypatch):
    seen = _built(tmp_path, monkeypatch, "H1")
    middleware = _middleware(seen)
    assert "ContextEditingMiddleware" not in middleware  # Makker no longer masks
    assert "OutputBudgetMiddleware" not in middleware
    assert "ToolResultOffloadMiddleware" in middleware
    assert "describe_output" not in _tool_names(seen)


def test_h0_is_one_tool_and_a_generic_prompt(tmp_path, monkeypatch):
    seen = _built(tmp_path, monkeypatch, "H0")
    assert seen == {"agent": seen["agent"]}  # create_deep_agent was not used
    tools = set(seen["agent"].nodes["tools"].bound.tools_by_name)
    assert tools == {"run_julia"}


def test_h2_and_its_ablations(tmp_path, monkeypatch):
    h2 = _built(tmp_path / "h2", monkeypatch, "H2")
    assert "describe_output" in _tool_names(h2)
    assert _middleware(h2)["OutputBudgetMiddleware"].budget == DEFAULT_BUDGET_CHARS
    assert any(label == "Benchmark condition" for _, label in h2["skills"] if _)
    noskill = _built(tmp_path / "noskill", monkeypatch, "H2-noskill")
    assert not any(
        isinstance(s, tuple) and s[1] == "Benchmark condition" for s in noskill["skills"]
    )
    assert "OutputBudgetMiddleware" in _middleware(noskill)
    nobudget = _built(tmp_path / "nobudget", monkeypatch, "H2-nobudget")
    assert "OutputBudgetMiddleware" not in _middleware(nobudget)
    assert "describe_output" in _tool_names(nobudget)


def test_data_map_only(tmp_path, monkeypatch):
    seen = _built(tmp_path, monkeypatch, "H1-map")
    assert "describe_output" in _tool_names(seen)
    assert "OutputBudgetMiddleware" not in _middleware(seen)


@pytest.mark.parametrize(
    ("name", "keep", "recoverable"),
    [("H1-mask", 3, False), ("H1-mask-keep8", 8, False), ("H1-mask-ref", 3, True)],
)
def test_masking_conditions(tmp_path, monkeypatch, name, keep, recoverable):
    edit = _middleware(_built(tmp_path, monkeypatch, name))["ContextEditingMiddleware"].edits[0]
    assert edit.trigger == MASK_TRIGGER_TOKENS
    assert edit.keep == keep
    assert (type(edit).__name__ == "RecoverableClearToolUsesEdit") is recoverable


def test_summarisation_fires_at_the_set_size(tmp_path, monkeypatch):
    summ = _middleware(_built(tmp_path, monkeypatch, "H1-summ"))
    summarizer = next(m for n, m in summ.items() if "Summarization" in n)
    assert summarizer._lc_helper.trigger == ("tokens", SUMMARY_TRIGGER_TOKENS)
    assert "ContextEditingMiddleware" not in summ


def test_subagent_conditions_build_an_orchestrator(tmp_path, monkeypatch):
    from makker.agent import builder

    for name, data_map in (("H1-sub", False), ("H1-map-sub", True)):
        seen: dict[str, Any] = {}

        def spy(seen=seen, **kwargs):
            seen.update(kwargs)
            return RunnableLambda(lambda x: x)

        monkeypatch.setattr(builder, "create_deep_agent", spy)
        orchestrator, _ = builder.build_agent(
            _session(tmp_path / name),
            model=_model(),
            harness_strategies=HarnessStrategies.condition(name),
        )
        assert set(orchestrator.nodes["tools"].bound.tools_by_name) == {"task"}
        assert ("describe_output" in {t.name for t in seen["tools"]}) is data_map


def test_invalid_combinations_rejected():
    with pytest.raises(ValueError):
        HarnessStrategies(mask_recoverable=True)
    with pytest.raises(ValueError):
        HarnessStrategies(minimal=True, subagent_per_question=True)
    with pytest.raises(ValueError):
        HarnessStrategies.condition("H3")


def _history(n: int) -> list:
    messages = [HumanMessage(content="question")]
    for i in range(n):
        messages.append(
            AIMessage(content="", tool_calls=[{"name": "run_julia", "args": {}, "id": f"c{i}"}])
        )
        messages.append(ToolMessage(content=f"output {i} " + "x" * 400, tool_call_id=f"c{i}"))
    return messages


def test_recoverable_masking_saves_and_names_the_file(tmp_path):
    edit = build_masking_middleware(10, 1, recoverable_dir=tmp_path).edits[0]
    messages = _history(3)
    edit.apply(messages, count_tokens=lambda m: 10_000)
    tools = [m for m in messages if isinstance(m, ToolMessage)]
    assert "output 2" in tools[2].content
    for i in (0, 1):
        assert str(tmp_path) in tools[i].content
        assert (tmp_path / f"call_c{i}.txt").read_text().startswith(f"output {i} ")
    again = _history(3)
    edit.apply(again, count_tokens=lambda m: 10_000)
    assert [m.content for m in again] == [m.content for m in messages]


def test_plain_masking_clears_to_a_placeholder(tmp_path):
    edit = build_masking_middleware(10, 1).edits[0]
    messages = _history(3)
    edit.apply(messages, count_tokens=lambda m: 10_000)
    tools = [m for m in messages if isinstance(m, ToolMessage)]
    assert tools[0].content == "[cleared]"
    assert "output 2" in tools[2].content


def test_below_trigger_nothing_cleared(tmp_path):
    edit = build_masking_middleware(10, 1, recoverable_dir=tmp_path).edits[0]
    messages = _history(3)
    edit.apply(messages, count_tokens=lambda m: 5)
    assert all("output" in m.content for m in messages if isinstance(m, ToolMessage))


def test_session_start_accepts_a_model_instance():
    # The eval solvers start sessions with a model object, not an id.
    from makker.models import measure_local_context

    measure_local_context(_model())
