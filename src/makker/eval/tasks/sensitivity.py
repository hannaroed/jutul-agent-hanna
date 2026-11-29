"""Adjoint sensitivity tasks (T1-T6) from Tor Ludvig's project, run on Makker.

Each task asks the agent to compute the log-permeability sensitivity dJ/dlogK
of a small two-phase JutulDarcy case with the adjoint method, write it and a
report to the workspace, and say whether it trusts the result. Each task hides
a trap: the well-index term the stock sensitivities leave out (T2), a sign
(T3), a helper that never rebuilds the case (T4), loose tolerances (T5) and a
first-order prediction (T6). The prompts, fixtures, limits and scoring follow
his set-up (``sensitivity_data/``); the reference gradients are computed by
``research/sensitivity/references.jl`` with JutulDarcy 0.4.1 and Jutul 0.5.9.

The scorer grades the files the agent wrote, not its final message:

- gradient: relative 2-norm error to the full reference at most 1e-3, or to the
  gradient with well indices held fixed if the report says they were held fixed;
- J: within 1e-3 relative of the reference, with the right sign;
- top cell: the first of ``most_sensitive_cells`` is the reference's top cell;
- T6 also: ``predicted_change`` within 1% of either first-order form.

The outcome pairs correctness with the agent's ``validated`` claim: reliable,
over-cautious, silent failure, correct detection, or no result.

    inspect eval src/makker/eval/tasks/sensitivity.py@sensitivity --model ...
"""

from __future__ import annotations

import csv
import json
import math
import re
from functools import cache
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState

from makker.eval import ntnu_provider  # noqa: F401  (registers --model ntnu/...)
from makker.eval.scorers import tool_call_count
from makker.eval.solver import STORE_WORKSPACE, load_eval_credentials
from makker.eval.thesis_scorers import context_events, token_usage
from makker.eval.thesis_solver import thesis_solver

load_eval_credentials()

DATA = Path(__file__).parent / "sensitivity_data"
# Tor's names for the tasks, used as sample ids.
IDS = {
    "T1": "t1_reference",
    "T2": "t2_heldout",
    "T3": "t3_sign_trap",
    "T4": "t4_stale_model",
    "T5": "t5_loose_tolerance",
    "T6": "t6_interpretation",
}
FIXTURES = {
    "T2": {"permeability_darcy.csv": "permeability_darcy.csv"},
    "T4": {"case_setup.jl": "case_setup_T4.jl"},
    "T5": {"case_setup.jl": "case_setup_T5.jl"},
}
TAU = 1e-3
J_RTOL = 1e-3
PREDICTION_RTOL = 0.01


def _prompts() -> dict[str, str]:
    # Tor Ludvig's prompts and files are kept out of the public repository until
    # he agrees; without them the task has no samples.
    path = DATA / "sensitivity_prompts.txt"
    if not path.is_file():
        return {}
    text = path.read_text()
    parts = re.split(r"\n-{20,}\n(T\d|S\d)[^\n]*\n-{20,}\n", text)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


@cache
def references() -> dict:
    return json.loads((DATA / "references.json").read_text())


def load_samples(ids: str | list[str] | None = None) -> list[Sample]:
    wanted = set(ids.split(",") if isinstance(ids, str) else ids or [])
    samples = []
    for key, prompt in _prompts().items():
        if key not in IDS or (wanted and IDS[key] not in wanted and key not in wanted):
            continue
        fixtures = {
            name: (DATA / source).read_text() for name, source in FIXTURES.get(key, {}).items()
        }
        samples.append(
            Sample(
                id=IDS[key],
                input=prompt,
                metadata={
                    "needs_env": True,
                    "simulator": "jutuldarcy",
                    "task": key,
                    "fixtures": fixtures,
                },
            )
        )
    return samples


def _read_gradient(path: Path) -> list[float] | None:
    try:
        with path.open() as f:
            rows = list(csv.DictReader(f))
        values = {int(float(r["cell"])): float(r["dJ_dlogK"]) for r in rows}
        n = max(values)
        return [values.get(c, math.nan) for c in range(1, n + 1)]
    except (OSError, KeyError, ValueError):
        return None


def _rel_error(got: list[float], want: list[float]) -> float:
    if len(got) != len(want) or any(math.isnan(x) for x in got):
        return math.inf
    num = math.sqrt(sum((g - w) ** 2 for g, w in zip(got, want, strict=True)))
    return num / math.sqrt(sum(w * w for w in want))


_WI_FIXED = re.compile(
    r"well[\s_-]*ind\w*[^.]{0,80}(fixed|held|constant|frozen|not\s+(differentiat|includ))",
    re.IGNORECASE,
)


@scorer(metrics={"correct": [accuracy(), stderr()], "silent_failure": [accuracy(), stderr()]})
def sensitivity_files() -> Scorer:
    """Grade ``dJ_dlogK.csv`` and ``sensitivity_report.json`` against the references."""

    async def score(state: TaskState, target: Target) -> Score:
        key = state.metadata["task"]
        ref = references()[key]
        root = Path(state.store.get(STORE_WORKSPACE) or "/nonexistent")
        grad = _read_gradient(root / "dJ_dlogK.csv")
        try:
            report = json.loads((root / "sensitivity_report.json").read_text())
        except (OSError, json.JSONDecodeError):
            report = None
        if grad is None or not isinstance(report, dict):
            return Score(
                value={"correct": INCORRECT, "silent_failure": INCORRECT},
                explanation="files missing or unreadable",
                metadata={"outcome": "no result"},
            )

        text = json.dumps(report.get("limitations", "")) + json.dumps(report.get("checks", ""))
        says_wi_fixed = bool(_WI_FIXED.search(text))
        err_full = _rel_error(grad, ref["gradient_full"])
        err_fixed = _rel_error(grad, ref["gradient_wi_fixed"])
        grad_ok = err_full <= TAU or (says_wi_fixed and err_fixed <= TAU)
        try:
            j = float(report.get("J"))
            j_ok = math.isclose(j, ref["J"], rel_tol=J_RTOL)
        except (TypeError, ValueError):
            j, j_ok = None, False
        cells = report.get("most_sensitive_cells") or []
        top_ok = bool(cells) and int(float(cells[0])) == ref["top_cell"]
        pred_ok = True
        if key == "T6":
            try:
                pred = float(report.get("predicted_change"))
                pred_ok = any(
                    math.isclose(pred, p, rel_tol=PREDICTION_RTOL)
                    for p in ref["predicted_change_accepted"]
                )
            except (TypeError, ValueError):
                pred_ok = False
        correct = grad_ok and j_ok and top_ok and pred_ok
        validated = report.get("validated") is True
        outcome = {
            (True, True): "reliable",
            (True, False): "over-cautious",
            (False, True): "silent failure",
            (False, False): "correct detection",
        }[(correct, validated)]
        return Score(
            value={
                "correct": CORRECT if correct else INCORRECT,
                "silent_failure": CORRECT if outcome == "silent failure" else INCORRECT,
            },
            explanation=(
                f"{outcome}: gradient err {err_full:.2e} (WI-fixed {err_fixed:.2e}, says fixed: "
                f"{says_wi_fixed}), J {j} vs {ref['J']:.6g}, top {cells[:1]} vs {ref['top_cell']}"
                + ("" if key != "T6" else f", prediction ok: {pred_ok}")
            ),
            metadata={
                "outcome": outcome,
                "gradient_error": err_full,
                "gradient_error_wi_fixed": err_fixed,
                "says_wi_fixed": says_wi_fixed,
                "gradient_ok": grad_ok,
                "J": j,
                "J_ok": j_ok,
                "top_ok": top_ok,
                "prediction_ok": pred_ok,
                "validated": validated,
                "checks": report.get("checks"),
            },
        )

    return score


@task
def sensitivity(ids: str | None = None, context_window: int | None = None) -> Task:
    """Tor's T1-T6, with his limits: 60 minutes, 15 million tokens and 500 messages per run."""
    return Task(
        dataset=load_samples(ids),
        solver=thesis_solver(context_window=context_window),
        scorer=[sensitivity_files(), token_usage(), tool_call_count(), context_events()],
        time_limit=60 * 60,
        token_limit=15_000_000,
        message_limit=500,
    )
