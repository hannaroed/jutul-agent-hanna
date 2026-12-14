"""Explicit harness controls for controlled comparisons.

The defaults are the stock harness, so an agent built without strategies is
exactly the one a normal session gets. Only switches the harness can honour
live here; a benchmark condition joins them when its mechanism exists.

The named conditions (``HarnessStrategies.condition``):

- ``H0`` minimal: the model with one ``run_julia`` tool and a generic prompt.
- ``H1`` default: the stock harness, unchanged. On Makker v0.4.0 its own context
  management moves older tool results to files once the context nears the
  compaction point, and summarises at that point; it no longer masks.
- ``H2`` budgeted: H1 plus an output budget on ``run_julia``, the
  ``describe_output`` tool and the output-semantics skill.
- ``H2-noskill`` and ``H2-nobudget``: the two ablations of H2.
- ``H1-map``: H1 plus only the ``describe_output`` tool.
- ``H1-mask``, ``H1-summ``, ``H1-mask-summ``: H1 with reactive context
  management set to fire early: tool-result masking (re-added for these
  conditions, ``agent.masking``) and the stock summariser.
- ``H1-map-mask``: H1 with the data map and early masking.
- ``H1-mask-ref``: H1-mask, but each cleared output is saved to a file named
  in the placeholder, so the agent can read it again (recoverable masking).
- ``H1-mask-keep8``: H1-mask keeping the eight most recent results, a
  sensitivity check on the masking window.
- ``H1-sub`` and ``H1-map-sub``: an orchestrator that hands every question to a
  fresh H1 (or H1-map) sub-agent; the sub-agents share one persistent Julia
  session, so loaded data persists while each question starts with an empty
  context.
"""

from dataclasses import asdict, dataclass, replace

# Reactive-condition sizes, in the harness's characters/4 estimate. On numeric
# output that is about 2.4x below the tokenizer, so masking starts near 30k real
# tokens and summarisation near 60k: well inside the window, so both fire.
MASK_TRIGGER_TOKENS = 12_000
SUMMARY_TRIGGER_TOKENS = 25_000


@dataclass(frozen=True)
class HarnessStrategies:
    # Kept for the condition names; masking itself only runs with mask_trigger_tokens.
    clear_tool_results: bool = True
    # H0: one run_julia tool and a generic prompt; none of the harness below.
    minimal: bool = False
    # Cap run_julia results at this many characters (agent.output_budget).
    output_budget_chars: int | None = None
    # Offer the describe_output tool (agent.describe_output).
    describe_output: bool = False
    # Load the output-semantics skill (agent/condition_skills).
    output_skill: bool = False
    # Interrupt a run_julia call after this many seconds (None: no limit). A
    # measurement-protocol setting, the same for every condition in a run.
    julia_timeout_s: float | None = None
    # Reactive context management at a set size (None: the stock, window-sized
    # triggers). Sizes are in the harness's own token estimate (characters / 4),
    # which undercounts numeric output about 2.4x against the model tokenizer.
    # Masking: clear older tool results past this size, keeping the last few.
    mask_trigger_tokens: int | None = None
    mask_keep: int = 3
    # Recoverable masking: save each cleared output to a file named in the
    # placeholder instead of discarding it.
    mask_recoverable: bool = False
    # Summarisation: the stock summariser compacts at this size instead of at the
    # budget's compaction point (the window and offloading are left as they are).
    summary_trigger_tokens: int | None = None
    # Per-question sub-agents: an orchestrator with only the ``task`` tool hands
    # each question to a fresh agent built from the other switches here.
    subagent_per_question: bool = False

    def __post_init__(self) -> None:
        for name in (
            "clear_tool_results",
            "minimal",
            "describe_output",
            "output_skill",
            "subagent_per_question",
            "mask_recoverable",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean")
        budget = self.output_budget_chars
        if budget is not None and (type(budget) is not int or budget <= 0):
            raise ValueError("output_budget_chars must be a positive integer or None")
        timeout = self.julia_timeout_s
        if timeout is not None and (type(timeout) not in (int, float) or timeout <= 0):
            raise ValueError("julia_timeout_s must be a positive number or None")
        for name in ("mask_trigger_tokens", "summary_trigger_tokens"):
            size = getattr(self, name)
            if size is not None and (type(size) is not int or size <= 0):
                raise ValueError(f"{name} must be a positive integer or None")
        if type(self.mask_keep) is not int or self.mask_keep < 0:
            raise ValueError("mask_keep must be a non-negative integer")
        if self.mask_recoverable and self.mask_trigger_tokens is None:
            raise ValueError("mask_recoverable needs mask_trigger_tokens")
        if self.mask_trigger_tokens is not None and not self.clear_tool_results:
            raise ValueError("mask_trigger_tokens needs clear_tool_results")
        reactive = self.mask_trigger_tokens is not None or self.summary_trigger_tokens is not None
        if self.minimal and (
            budget is not None
            or self.describe_output
            or self.output_skill
            or reactive
            or self.subagent_per_question
        ):
            raise ValueError("the minimal harness takes no other harness switches")

    def to_dict(self) -> dict[str, bool | int | float | None]:
        return asdict(self)

    @classmethod
    def condition(cls, name: str) -> "HarnessStrategies":
        """The strategies for a named benchmark condition (case-insensitive)."""
        from makker.agent.output_budget import DEFAULT_BUDGET_CHARS

        h2 = cls(output_budget_chars=DEFAULT_BUDGET_CHARS, describe_output=True, output_skill=True)
        mask = {"mask_trigger_tokens": MASK_TRIGGER_TOKENS}
        summary = {"summary_trigger_tokens": SUMMARY_TRIGGER_TOKENS}
        conditions = {
            "h0": cls(minimal=True),
            "h1": cls(),
            "h2": h2,
            "h2-noskill": replace(h2, output_skill=False),
            "h2-nobudget": replace(h2, output_budget_chars=None),
            "h1-map": cls(describe_output=True),
            "h1-mask": cls(**mask),
            "h1-summ": cls(**summary),
            "h1-mask-summ": cls(**mask, **summary),
            "h1-map-mask": cls(describe_output=True, **mask),
            "h1-mask-ref": cls(**mask, mask_recoverable=True),
            "h1-mask-keep8": cls(**mask, mask_keep=8),
            "h1-sub": cls(subagent_per_question=True),
            "h1-map-sub": cls(describe_output=True, subagent_per_question=True),
        }
        try:
            return conditions[name.lower()]
        except KeyError:
            raise ValueError(f"unknown condition {name!r}; one of {sorted(conditions)}") from None
