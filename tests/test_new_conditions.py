"""The per-question sub-agent and recoverable-masking conditions."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from jutul_agent.agent.context_editing import build_context_editing_middleware
from jutul_agent.agent.strategies import MASK_TRIGGER_TOKENS, HarnessStrategies


def test_new_conditions_resolve():
    sub = HarnessStrategies.condition("H1-sub")
    assert sub.subagent_per_question and not sub.describe_output
    map_sub = HarnessStrategies.condition("H1-map-sub")
    assert map_sub.subagent_per_question and map_sub.describe_output
    ref = HarnessStrategies.condition("H1-mask-ref")
    assert ref.mask_recoverable and ref.mask_trigger_tokens == MASK_TRIGGER_TOKENS
    assert ref.mask_keep == HarnessStrategies.condition("H1-mask").mask_keep
    keep8 = HarnessStrategies.condition("H1-mask-keep8")
    assert keep8.mask_keep == 8 and not keep8.mask_recoverable


def test_invalid_combinations_rejected():
    with pytest.raises(ValueError):
        HarnessStrategies(mask_recoverable=True)
    with pytest.raises(ValueError):
        HarnessStrategies(minimal=True, subagent_per_question=True)


def _history(n: int) -> list:
    messages = [HumanMessage(content="question")]
    for i in range(n):
        messages.append(
            AIMessage(content="", tool_calls=[{"name": "run_julia", "args": {}, "id": f"c{i}"}])
        )
        messages.append(ToolMessage(content=f"output {i} " + "x" * 400, tool_call_id=f"c{i}"))
    return messages


def _edit(middleware):
    return middleware.edits[0]


def test_recoverable_masking_saves_and_names_the_file(tmp_path):
    edit = _edit(
        build_context_editing_middleware(trigger_tokens=10, keep=1, recoverable_dir=tmp_path)
    )
    messages = _history(3)
    edit.apply(messages, count_tokens=lambda m: 10_000)
    tools = [m for m in messages if isinstance(m, ToolMessage)]
    # The two older outputs are cleared, the most recent is kept.
    assert "output 2" in tools[2].content
    for i in (0, 1):
        assert str(tmp_path) in tools[i].content
        saved = (tmp_path / f"call_c{i}.txt").read_text()
        assert saved.startswith(f"output {i} ")
    # Applying again to a fresh copy gives the same placeholders (idempotent).
    again = _history(3)
    edit.apply(again, count_tokens=lambda m: 10_000)
    assert [m.content for m in again] == [m.content for m in messages]


def test_plain_masking_unchanged(tmp_path):
    edit = _edit(build_context_editing_middleware(trigger_tokens=10, keep=1))
    messages = _history(3)
    edit.apply(messages, count_tokens=lambda m: 10_000)
    tools = [m for m in messages if isinstance(m, ToolMessage)]
    assert tools[0].content == "[cleared]"
    assert not list(tmp_path.iterdir())


def test_below_trigger_nothing_cleared(tmp_path):
    edit = _edit(
        build_context_editing_middleware(trigger_tokens=10, keep=1, recoverable_dir=tmp_path)
    )
    messages = _history(3)
    edit.apply(messages, count_tokens=lambda m: 5)
    assert all("output" in m.content for m in messages if isinstance(m, ToolMessage))
