"""Inspect model provider for NTNU's hosted LLM API: ``--model ntnu/<model id>``.

NTNU serves open-weight models behind an OpenAI-compatible (LiteLLM) gateway,
so this is Inspect's generic OpenAI-compatible API with a few differences:

- The base URL defaults to NTNU's, and the key is read from ``NTNU_API_KEY``.
- Consecutive system messages are merged into one: the agent's system prompt
  reaches Inspect as several blocks through the agent bridge, and chat templates
  such as Qwen's reject any system message that is not the first message.
- Assistant turns in the history carry no earlier reasoning. The agent bridge
  hands a model's reasoning back to the agent as ``<think>...</think>`` text
  (and an empty answer as "(no content)"), which the agent then resends; some
  models copy it and stop answering (Kimi K2.6 did). jutul-agent's own client
  never resends reasoning, so neither does this.
- For Kimi models, tool-call ids in the history are renamed to the form Kimi's
  chat template expects, ``functions.<name>:<index>`` (the form Kimi generates
  itself). The bridge renames ids, and with foreign ids Kimi stopped answering
  after its first tool result.
- Tool-call names in the history are stripped of surrounding whitespace. A model
  that once emits a padded name (seen with Mistral) would otherwise have every
  later request rejected by the gateway; the call itself already failed as an
  unknown tool, as it would in a normal session.

Importing this module registers the provider (the sim_qa task does).
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    modelapi,
)

NTNU_BASE_URL = "https://llm.hpc.ntnu.no/v1"


@modelapi(name="ntnu")
def ntnu() -> type:
    from inspect_ai.model._providers.openai_compatible import OpenAICompatibleAPI

    class NTNUAPI(OpenAICompatibleAPI):
        def __init__(
            self,
            model_name: str,
            base_url: str | None = None,
            api_key: str | None = None,
            config: GenerateConfig | None = None,
            **model_args: Any,
        ) -> None:
            super().__init__(
                model_name=model_name,
                base_url=base_url,
                api_key=api_key,
                config=config or GenerateConfig(),
                service="NTNU",
                service_base_url=NTNU_BASE_URL,
                **model_args,
            )

        def collapse_system_messages(self) -> bool:
            return True

        async def generate(self, input, tools, tool_choice, config):  # type: ignore[override]
            messages = _clean_history(input)
            if "kimi" in self.model_name.lower():
                messages = _kimi_tool_ids(messages)
            return await super().generate(messages, tools, tool_choice, config)

    return NTNUAPI


_REPLAYED_REASONING = re.compile(r"<think>.*?</think>|\(no content\)", re.DOTALL)


def _clean_text(text: str) -> str:
    return _REPLAYED_REASONING.sub("", text).strip()


def _clean_history(messages: list) -> list:
    """Assistant turns without replayed reasoning or padded tool names."""
    out = []
    for message in messages:
        if isinstance(message, ChatMessageAssistant):
            update = {}
            if isinstance(message.content, str):
                cleaned = _clean_text(message.content)
                if cleaned != message.content:
                    update["content"] = cleaned
            else:
                blocks = [
                    _clean_block(block)
                    for block in message.content
                    if not isinstance(block, ContentReasoning)
                ]
                blocks = [b for b in blocks if not (isinstance(b, ContentText) and not b.text)]
                if blocks != message.content:
                    update["content"] = blocks or ""
            calls = message.tool_calls
            if calls and any(call.function != call.function.strip() for call in calls):
                update["tool_calls"] = [replace(c, function=c.function.strip()) for c in calls]
            if update:
                message = message.model_copy(update=update)
        out.append(message)
    return out


def _clean_block(block):
    if isinstance(block, ContentText):
        cleaned = _clean_text(block.text)
        return block if cleaned == block.text else block.model_copy(update={"text": cleaned})
    return block


def _kimi_tool_ids(messages: list) -> list:
    """Tool-call ids renamed to ``functions.<name>:<index>``, results to match."""
    renamed: dict[str, str] = {}
    out = []
    for message in messages:
        if isinstance(message, ChatMessageAssistant) and message.tool_calls:
            calls = []
            for call in message.tool_calls:
                renamed[call.id] = f"functions.{call.function}:{len(renamed)}"
                calls.append(replace(call, id=renamed[call.id]))
            message = message.model_copy(update={"tool_calls": calls})
        elif isinstance(message, ChatMessageTool) and message.tool_call_id in renamed:
            message = message.model_copy(update={"tool_call_id": renamed[message.tool_call_id]})
        out.append(message)
    return out
