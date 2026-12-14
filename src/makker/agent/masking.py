"""Tool-result masking at a set size: a harness condition for the report's comparisons.

Makker v0.4.0 no longer masks: it moves older tool results to files (``offload``).
The report's masking conditions (``HarnessStrategies.mask_trigger_tokens``) re-add
the masking that earlier versions used: langchain's ``ContextEditingMiddleware``
clears all but the most recent tool results to a placeholder once the context,
in the harness's own estimate (characters / 4), passes a set size. It edits a copy
of each request and leaves the conversation itself intact. The recoverable variant
saves each cleared output to a file and names that file in the placeholder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Tools whose small, structured result the agent refers back to by value.
_NEVER_CLEAR: tuple[str, ...] = ("record_attempt",)


def _recoverable_clear_edit(store_dir: Path, **kwargs: Any) -> Any:
    """A ``ClearToolUsesEdit`` that saves each cleared output to a file first."""
    from langchain.agents.middleware import ClearToolUsesEdit
    from langchain_core.messages import AIMessage, ToolMessage

    class RecoverableClearToolUsesEdit(ClearToolUsesEdit):
        def apply(self, messages: list[Any], *, count_tokens: Any) -> None:
            if count_tokens(messages) <= self.trigger:
                return
            candidates = [(i, m) for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
            candidates = (
                [] if self.keep >= len(candidates) else candidates[: len(candidates) - self.keep]
            )
            excluded = set(self.exclude_tools)
            store_dir.mkdir(parents=True, exist_ok=True)
            for idx, tool_message in candidates:
                if tool_message.response_metadata.get("context_editing", {}).get("cleared"):
                    continue
                ai_message = next(
                    (m for m in reversed(messages[:idx]) if isinstance(m, AIMessage)), None
                )
                call = next(
                    (
                        c
                        for c in (ai_message.tool_calls if ai_message else [])
                        if c.get("id") == tool_message.tool_call_id
                    ),
                    None,
                )
                if call is None or (tool_message.name or call["name"]) in excluded:
                    continue
                safe = "".join(
                    ch if ch.isalnum() or ch in "-_" else "_"
                    for ch in str(tool_message.tool_call_id)
                )
                path = store_dir / f"call_{safe}.txt"
                if not path.exists():
                    content = tool_message.content
                    path.write_text(content if isinstance(content, str) else str(content))
                messages[idx] = tool_message.model_copy(
                    update={
                        "artifact": None,
                        "content": (
                            f"[cleared; the full output is saved in {path}. Read that "
                            "file (with read_file, or read(path, String) in Julia) if you "
                            "need it again.]"
                        ),
                        "response_metadata": {
                            **tool_message.response_metadata,
                            "context_editing": {
                                "cleared": True,
                                "strategy": "clear_tool_uses_recoverable",
                            },
                        },
                    }
                )

    return RecoverableClearToolUsesEdit(**kwargs)


def build_masking_middleware(
    trigger_tokens: int, keep: int, recoverable_dir: Path | None = None
) -> Any:
    """Clear all but the ``keep`` newest tool results once the context passes ``trigger_tokens``."""
    from langchain.agents.middleware import ClearToolUsesEdit, ContextEditingMiddleware

    settings = {"trigger": trigger_tokens, "keep": keep, "exclude_tools": _NEVER_CLEAR}
    edit = (
        _recoverable_clear_edit(recoverable_dir, **settings)
        if recoverable_dir is not None
        else ClearToolUsesEdit(**settings)
    )
    return ContextEditingMiddleware(edits=[edit])
