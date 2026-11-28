"""Cost scorers for the report's experiments: what a run cost, whatever was asked."""

from __future__ import annotations

from inspect_ai.scorer import Score, Scorer, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState

from makker.eval.scorers import _trace_events
from makker.trace import schema


@scorer(metrics={"*": [mean(), stderr()]})
def token_usage() -> Scorer:
    """Token cost from the trace's ``model_usage`` events.

    ``peak_input`` is the largest single prompt, the context size the run
    actually reached; ``cached`` is the prompt tokens the provider served from
    its cache (0 when it reports none).
    """

    async def score(state: TaskState, target: Target) -> Score:
        usage = [e.payload for e in _trace_events(state) if e.kind == schema.MODEL_USAGE]
        value = {
            "input": sum(int(u.get("input_tokens") or 0) for u in usage),
            "output": sum(int(u.get("output_tokens") or 0) for u in usage),
            "cached": sum(
                int((u.get("input_token_details") or {}).get("cache_read") or 0) for u in usage
            ),
            "peak_input": max((int(u.get("input_tokens") or 0) for u in usage), default=0),
            "model_calls": len(usage),
        }
        return Score(value=value, explanation=f"{value}")

    return score


@scorer(metrics=[mean(), stderr()])
def context_events() -> Scorer:
    """How often the context was compacted, and how often results were moved to files."""

    async def score(state: TaskState, target: Target) -> Score:
        events = _trace_events(state)
        compactions = sum(1 for e in events if e.kind == schema.CONTEXT_COMPACTION)
        offloads = sum(1 for e in events if e.kind == schema.CONTEXT_OFFLOAD)
        return Score(
            value=compactions + offloads,
            explanation=f"{compactions} compactions, {offloads} offloads",
            metadata={"compactions": compactions, "offloads": offloads},
        )

    return score
