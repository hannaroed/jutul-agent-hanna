"""The NTNU Inspect provider's request clean-up."""

from __future__ import annotations

from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
)
from inspect_ai.tool import ToolCall

from jutul_agent.eval.ntnu_provider import _clean_history, _kimi_tool_ids


def _call(name: str) -> list[ToolCall]:
    return [ToolCall(id="a", function=name, arguments={})]


def test_padded_tool_names_are_stripped_in_the_history() -> None:
    padded = ChatMessageAssistant(content="", tool_calls=_call("\t\t run_julia"))
    clean = ChatMessageAssistant(content="", tool_calls=_call("run_julia"))
    out = _clean_history([ChatMessageUser(content="hi"), padded, clean])
    assert [m.tool_calls[0].function for m in out[1:]] == ["run_julia", "run_julia"]
    assert out[2] is clean  # untouched messages are passed through as they are
    assert padded.tool_calls[0].function == "\t\t run_julia"  # the input is not mutated


def test_replayed_reasoning_is_dropped_from_assistant_turns() -> None:
    as_text = ChatMessageAssistant(
        content="\n<think> load the file </think>\n(no content)", tool_calls=_call("run_julia")
    )
    as_blocks = ChatMessageAssistant(
        content=[ContentReasoning(reasoning="plan"), ContentText(text="<think>x</think>Done: 16")]
    )
    out = _clean_history([as_text, as_blocks])
    assert out[0].content == "" and out[0].tool_calls[0].function == "run_julia"
    assert out[1].content == [ContentText(text="Done: 16")]
    # A user's own text is never touched.
    user = ChatMessageUser(content="(no content) <think>")
    assert _clean_history([user])[0] is user


def test_kimi_tool_ids_follow_its_own_format() -> None:
    first = ChatMessageAssistant(
        content="", tool_calls=[ToolCall(id="toolu_a", function="run_julia", arguments={})]
    )
    result = ChatMessageTool(content="ok", tool_call_id="toolu_a", function="run_julia")
    second = ChatMessageAssistant(
        content="", tool_calls=[ToolCall(id="toolu_b", function="describe_output", arguments={})]
    )
    out = _kimi_tool_ids([ChatMessageUser(content="q"), first, result, second])
    assert out[1].tool_calls[0].id == "functions.run_julia:0"
    assert out[2].tool_call_id == "functions.run_julia:0"
    assert out[3].tool_calls[0].id == "functions.describe_output:1"
