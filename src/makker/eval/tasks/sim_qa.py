"""Simulation-output questions: the project-report benchmark run through Makker.

The benchmark lives in the repository's ``bench/`` folder, apart from the agent
code: saved simulation output (``bench/data``), scientist-phrased questions
(``bench/questions``), oracle answers computed in Julia (``bench/answers.json``)
and a unit-aware grader (``bench/grader.py``). This module only adapts it to
Inspect so the stock harness can be measured on it. Every harness gets the same
prompt: the dataset's context, where its files are and how to read them, the
question, and the answer format.

    inspect eval src/makker/eval/tasks/sim_qa.py@sim_qa --model ... \
        -T suite=marathon -T order=1 -T harness=H1-map -T context_window=65536
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from functools import cache
from pathlib import Path
from typing import Any

import yaml
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    mean,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState

from makker.eval import ntnu_provider  # noqa: F401  (registers --model ntnu/...)
from makker.eval.scorers import tool_call_count
from makker.eval.solver import load_eval_credentials
from makker.eval.thesis_scorers import context_events, token_usage
from makker.eval.thesis_solver import STORE_TURN_REPLIES, thesis_solver

load_eval_credentials()

BENCH_ENV_VAR = "JUTUL_BENCH_DIR"
# Every condition gets the same limit per run_julia call: without one, a runaway
# print can hold a sample until its time limit.
JULIA_TIMEOUT_S = 600

_ANSWER_FORMAT = {
    "quantity": '{"value": <number>, "unit": "<unit>"}',
    "choice": '{"choice": "<name>"}',
}

PROMPT = """{context}

The saved output is in {location}. It is JLD2 data of plain Julia dictionaries \
and arrays, all in SI units; read it with `Jutul.JLD2.load(path)`. Analyse the \
saved output; do not re-run the simulation.

Question: {question}

End your reply with the answer as one JSON object on its own line: {answer_format}"""

# A later question in a multi-turn session: same output, already introduced.
FOLLOW_UP = """Next question about the same saved output.

Question: {question}

End your reply with the answer as one JSON object on its own line: {answer_format}"""


def bench_dir() -> Path:
    """The benchmark folder: ``$JUTUL_BENCH_DIR``, else ``bench/`` of the report's checkout."""
    configured = os.environ.get(BENCH_ENV_VAR)
    return (
        Path(configured)
        if configured
        else Path(__file__).resolve().parents[5] / "jutul-agent-hanna" / "bench"
    )


@cache
def _grader() -> Any:
    spec = importlib.util.spec_from_file_location("bench_grader", bench_dir() / "grader.py")
    module = importlib.util.module_from_spec(spec)
    # Registered before running it: dataclasses look their module up by name.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _location(data: Path, dataset: str) -> str:
    # The real path: the data lives outside the repository (bench/data may be a
    # link to it), so the prompt never points an agent at the folder that holds
    # the oracles and answers. In the main run, agents with file tools that were
    # given a path inside bench/ found and read the oracles.
    path = data.resolve() / dataset
    if path.is_dir():
        files = sorted(p.name for p in path.glob("*.jld2"))
        return f"the folder {path} ({len(files)} files: {files[0]} ... {files[-1]})"
    return f"the file {path}.jld2"


# Question folder and answer file per suite: the 40 core questions, or the RQ3
# set (8 questions posed at three output sizes).
SUITES = {"core": ("questions", "answers.json"), "scale": ("questions_scale", "answers_scale.json")}
# Multi-turn sessions: every question of one dataset asked in turn in a single
# session, for each core dataset and the largest output of the scale set.
SESSIONS = [
    ("questions", "answers.json", "*.yaml"),
    ("questions_scale", "answers_scale.json", "co2_large.yaml"),
]


# Typing slips a person makes when writing a question quickly: one slip per
# about eight words, never in a word with a digit, underscore or capital (so
# numbers, units, scenario and well names stay intact), plus a lower-case start
# and, for some questions, no closing question mark. Seeded by question id, so
# every run sees the same typos.
TYPO_RATE = 0.12
_KEYBOARD = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]


def _neighbour(c: str, rng: Any) -> str:
    for row in _KEYBOARD:
        i = row.find(c)
        if i >= 0:
            return (
                row[max(0, i - 1)]
                if rng.random() < 0.5 and i > 0
                else row[min(len(row) - 1, i + 1)]
            )
    return c


def add_typos(text: str, key: str, rate: float = TYPO_RATE) -> str:
    """``text`` with human-like typing slips, the same for the same ``key``."""
    import random
    import re
    import zlib

    rng = random.Random(zlib.crc32(key.encode()))

    def slip(m: re.Match) -> str:
        w = m.group(0)
        if len(w) < 4 or not w.isalpha() or not w.islower() or rng.random() >= rate:
            return w
        i = rng.randrange(1, len(w) - 1)
        kind = rng.choice(["swap", "drop", "double", "key"])
        if kind == "swap":
            return w[:i] + w[i + 1] + w[i] + w[i + 2 :]
        if kind == "drop":
            return w[:i] + w[i + 1 :]
        if kind == "double":
            return w[:i] + w[i] + w[i:]
        return w[:i] + _neighbour(w[i], rng) + w[i + 1 :]

    out = re.sub(r"[A-Za-z_0-9]+", slip, text)
    if out[:1].isupper() and out[1:2].islower():
        out = out[0].lower() + out[1:]
    if out.endswith("?") and rng.random() < 0.5:
        out = out[:-1]
    return out


def load_samples(
    dataset: str | None = None,
    tier: str | None = None,
    ids: str | list[str] | None = None,
    suite: str = "core",
    typos: bool = False,
) -> list[Sample]:
    """One sample per bench question, optionally filtered."""
    root = bench_dir()
    folder, answer_file = SUITES[suite]
    answers = json.loads((root / answer_file).read_text())
    wanted = set(ids.split(",") if isinstance(ids, str) else ids or [])
    samples = []
    for path in sorted((root / folder).glob("*.yaml")):
        doc = yaml.safe_load(path.read_text())
        if dataset and doc["dataset"] != dataset:
            continue
        for q in doc["questions"]:
            if (tier and q["tier"] != tier) or (wanted and q["id"] not in wanted):
                continue
            question = " ".join(q["question"].split())
            prompt = PROMPT.format(
                context=doc["context"].strip(),
                location=_location(root / "data", doc["dataset"]),
                question=add_typos(question, q["id"]) if typos else q["question"].strip(),
                answer_format=_ANSWER_FORMAT[q["answer"]["type"]],
            )
            samples.append(
                Sample(
                    id=q["id"],
                    input=prompt,
                    metadata={
                        "needs_env": True,
                        "simulator": "jutuldarcy",
                        "dataset": doc["dataset"],
                        "tier": q["tier"],
                        "tags": q.get("tags", {}),
                        "answer_spec": q["answer"],
                        "oracle": answers[q["id"]],
                        "expected": json.dumps(answers[q["id"]]),
                    },
                )
            )
    return samples


def load_sessions(dataset: str | None = None) -> list[Sample]:
    """One sample per dataset: its questions asked one after another."""
    root = bench_dir()
    samples = []
    for folder, answer_file, pattern in SESSIONS:
        answers = json.loads((root / answer_file).read_text())
        for path in sorted((root / folder).glob(pattern)):
            doc = yaml.safe_load(path.read_text())
            if dataset and doc["dataset"] != dataset:
                continue
            turns = [
                {
                    "id": q["id"],
                    "tier": q["tier"],
                    "answer_spec": q["answer"],
                    "oracle": answers[q["id"]],
                    "format": _ANSWER_FORMAT[q["answer"]["type"]],
                    "question": q["question"].strip(),
                }
                for q in doc["questions"]
            ]
            first, *rest = turns
            samples.append(
                Sample(
                    id=f"session-{doc['dataset']}",
                    input=PROMPT.format(
                        context=doc["context"].strip(),
                        location=_location(root / "data", doc["dataset"]),
                        question=first["question"],
                        answer_format=first["format"],
                    ),
                    metadata={
                        "needs_env": True,
                        "simulator": "jutuldarcy",
                        "dataset": doc["dataset"],
                        "questions": turns,
                        "turns": [
                            FOLLOW_UP.format(question=t["question"], answer_format=t["format"])
                            for t in rest
                        ],
                    },
                )
            )
    return samples


# Long sessions: all 40 core questions in one conversation, dataset by dataset.
# Each order is a seeded shuffle of the datasets (questions keep their order
# within a dataset, since some build on the one before), so position in the
# session is not tied to one dataset or difficulty.
MARATHON_ORDERS = 5
MARATHON_SEED = 2026


def marathon_orders(n: int = MARATHON_ORDERS, seed: int = MARATHON_SEED) -> list[list[str]]:
    """``n`` distinct dataset orders, the same on every run."""
    import random

    root = bench_dir()
    names = sorted(
        yaml.safe_load(p.read_text())["dataset"] for p in (root / "questions").glob("*.yaml")
    )
    rng = random.Random(seed)
    orders: list[list[str]] = []
    while len(orders) < n:
        order = names[:]
        rng.shuffle(order)
        if order not in orders:
            orders.append(order)
    return orders


def load_marathons(order: int | None = None) -> list[Sample]:
    """One sample per dataset order: every core question asked in one session."""
    root = bench_dir()
    answers = json.loads((root / "answers.json").read_text())
    docs = {
        doc["dataset"]: doc
        for doc in (yaml.safe_load(p.read_text()) for p in (root / "questions").glob("*.yaml"))
    }
    samples = []
    for k, names in enumerate(marathon_orders(), start=1):
        if order is not None and k != order:
            continue
        turns, prompts = [], []
        for name in names:
            doc = docs[name]
            for j, q in enumerate(doc["questions"]):
                fmt = _ANSWER_FORMAT[q["answer"]["type"]]
                turns.append(
                    {
                        "id": q["id"],
                        "dataset": name,
                        "tier": q["tier"],
                        "answer_spec": q["answer"],
                        "oracle": answers[q["id"]],
                        "format": fmt,
                        "question": q["question"].strip(),
                    }
                )
                # A new dataset is introduced in full; later questions on it are follow-ups.
                prompts.append(
                    PROMPT.format(
                        context=doc["context"].strip(),
                        location=_location(root / "data", name),
                        question=q["question"].strip(),
                        answer_format=fmt,
                    )
                    if j == 0
                    else FOLLOW_UP.format(question=q["question"].strip(), answer_format=fmt)
                )
        samples.append(
            Sample(
                id=f"marathon-{k}",
                input=prompts[0],
                metadata={
                    "needs_env": True,
                    "simulator": "jutuldarcy",
                    "dataset": "all",
                    "order": names,
                    "questions": turns,
                    "turns": prompts[1:],
                },
            )
        )
    return samples


def load_construct(ids: str | list[str] | None = None) -> list[Sample]:
    """One sample per model-construction task (``bench/construct/tasks.yaml``)."""
    doc = yaml.safe_load((bench_dir() / "construct" / "tasks.yaml").read_text())
    wanted = set(ids.split(",") if isinstance(ids, str) else ids or [])
    grid = " ".join(doc["grid"].split())
    samples = []
    for t in doc["tasks"]:
        if wanted and t["id"] not in wanted:
            continue
        request = " ".join(t["request"].split()).format(grid=grid)
        save = doc["common"].format(save=" ".join(t["save"].split()))
        samples.append(
            Sample(
                id=t["id"],
                input=f"{request}\n\n{save}",
                metadata={"needs_env": True, "simulator": "jutuldarcy", "tier": t["tier"]},
            )
        )
    return samples


@scorer(metrics=[accuracy(), stderr()])
def construct_checks() -> Scorer:
    """Run ``bench/construct/check.jl`` on the saved ``result.jld2``; correct if every check passes."""
    import asyncio
    import subprocess

    from makker.eval.solver import STORE_WORKSPACE

    async def score(state: TaskState, target: Target) -> Score:
        root = state.store.get(STORE_WORKSPACE)
        path = Path(root) / "result.jld2" if root else None
        if path is None or not path.is_file():
            return Score(
                value=INCORRECT, explanation="no result.jld2 saved", metadata={"checks": {}}
            )
        bench = bench_dir()
        proc = await asyncio.to_thread(
            subprocess.run,
            [
                "julia",
                f"--project={bench}",
                str(bench / "construct" / "check.jl"),
                state.sample_id,
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        try:
            out = json.loads(proc.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            return Score(
                value=INCORRECT,
                explanation=f"checker failed: {proc.stderr[-300:]}",
                metadata={"checks": {}},
            )
        checks = out.get("checks", {})
        passed = sum(bool(v) for v in checks.values())
        ok = bool(checks) and all(checks.values())
        return Score(
            value=CORRECT if ok else INCORRECT,
            explanation=f"{passed} of {len(checks)} checks pass; failed: {[k for k, v in checks.items() if not v]}",
            metadata={
                "checks": checks,
                "notes": out.get("notes", {}),
                "share": passed / max(1, len(checks)),
            },
        )

    return score


@scorer(metrics=[mean(), stderr()])
def session_answers() -> Scorer:
    """Share of a session's questions answered correctly; per-turn grades in metadata."""

    async def score(state: TaskState, target: Target) -> Score:
        grader = _grader()
        replies = state.store.get(STORE_TURN_REPLIES) or []
        turns = []
        for i, q in enumerate(state.metadata["questions"]):
            reply = replies[i] if i < len(replies) else ""
            answer = grader.parse_answer(reply)
            result = grader.grade(answer, q["oracle"], q["answer_spec"])
            turns.append(
                {
                    "turn": i + 1,
                    "id": q["id"],
                    "tier": q["tier"],
                    "correct": result.correct,
                    "answer": answer,
                    "reason": result.reason if reply else "no reply (session ended)",
                }
            )
        return Score(
            value=sum(t["correct"] for t in turns) / len(turns),
            explanation=f"{sum(t['correct'] for t in turns)} of {len(turns)} correct",
            metadata={"turns": turns},
        )

    return score


@scorer(metrics=[accuracy(), stderr()])
def bench_answer() -> Scorer:
    """Grade the final reply's JSON answer against the oracle, unit-aware."""

    async def score(state: TaskState, target: Target) -> Score:
        grader = _grader()
        text = state.output.completion if state.output else ""
        answer = grader.parse_answer(text)
        result = grader.grade(answer, state.metadata["oracle"], state.metadata["answer_spec"])
        return Score(
            value=CORRECT if result.correct else INCORRECT,
            answer=json.dumps(answer) if answer is not None else None,
            explanation=result.reason,
            metadata={"tier": state.metadata["tier"], "value": result.value_in_expected_unit},
        )

    return score


# The conditions run on Makker: its default harness, and the default with the data map.
HARNESSES = {"H1": False, "H1-map": True}


@task
def sim_qa(
    dataset: str | None = None,
    tier: str | None = None,
    ids: str | None = None,
    harness: str = "H1",
    suite: str = "core",
    order: int | None = None,
    typos: bool = False,
    context_window: int | None = None,
) -> Task:
    """``harness``: H1 (Makker's default) or H1-map (with the data map).

    ``suite``: core, scale, session (each dataset's questions in one session),
    marathon (all 40 core questions in one session; ``order`` picks one of the
    dataset orders) or construct. ``context_window`` runs the agent as if its
    model had that many tokens.
    """
    if harness not in HARNESSES:
        raise ValueError(f"harness must be one of {sorted(HARNESSES)}, not {harness!r}")
    marathon = suite == "marathon"
    session = suite == "session" or marathon
    construct = suite == "construct"
    if construct:
        samples = load_construct(ids)
    elif marathon:
        samples = load_marathons(order)
    elif session:
        samples = load_sessions(dataset)
    else:
        samples = load_samples(dataset, tier, ids, suite, typos=typos)
    return Task(
        dataset=samples,
        solver=thesis_solver(data_map=HARNESSES[harness], context_window=context_window),
        scorer=[
            construct_checks() if construct else session_answers() if session else bench_answer(),
            token_usage(),
            tool_call_count(),
            context_events(),
        ],
        time_limit=16 * 3600 if marathon else 6 * 3600 if session else 3600 if construct else 1800,
        message_limit=None if session else 120,
    )
