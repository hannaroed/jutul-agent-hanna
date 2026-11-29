"""Analyse the multi-turn sessions and the H1 + data map condition of a tagged run.

    uv run --no-sync --with matplotlib python research/sessions.py --tag next-v1

A session asks every question of one dataset in turn, in one conversation
(sim_qa suite "session"). Per turn it records correctness, the context size and
whether the context was compacted, and compares each question's accuracy in a
session with the same question asked alone (single-turn runs of --baseline, plus
this tag's single-turn runs for conditions the baseline lacks). Writes
session_turns.csv, sessions.json and sessions.png to research/results/<tag>/.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path

from analyze import (
    OUT,
    bootstrap_ci,
    contaminated,
    infrastructure,
    load_grader,
    paired_permutation,
    per_question,
    rows,
    tagged_logs,
)
from inspect_ai.log import read_eval_log

HARNESSES = ["H0", "H1", "H2", "H1-map"]
NAMES = {"H0": "H0 minimal", "H1": "H1 default", "H2": "H2 budgeted", "H1-map": "H1 + data map"}
# Validated categorical slots (dataviz reference palette), in fixed order.
COLORS = {"H1": "#2a78d6", "H2": "#eb6834", "H0": "#1baf7a", "H1-map": "#eda100"}


def turn_trace(db: str | None) -> list[dict]:
    """Per user turn: largest prompt, input tokens, compactions and tool calls."""
    if not db or not Path(db).exists():
        return []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    events = con.execute("select kind, payload_json from events order by id").fetchall()
    con.close()
    turns: list[dict] = []
    for kind, payload in events:
        if kind == "message_user":
            turns.append({"peak": 0, "input": 0, "compactions": 0, "tools": 0})
        elif not turns:
            continue
        elif kind == "model_usage":
            tokens = json.loads(payload).get("input_tokens") or 0
            turns[-1]["peak"] = max(turns[-1]["peak"], tokens)
            turns[-1]["input"] += tokens
        elif kind == "context_compaction":
            turns[-1]["compactions"] += 1
        elif kind == "tool_call":
            turns[-1]["tools"] += 1
    return turns


def session_rows(paths: list[Path]):
    """One row per question asked in a session."""
    for path in paths:
        log = read_eval_log(str(path))
        if log.eval.task_args.get("suite") != "session":
            continue
        epoch = next((t for t in log.eval.tags or [] if t.startswith("epoch-")), "")
        for s in log.samples or []:
            score = (s.scores or {}).get("session_answers")
            graded = (score.metadata or {}).get("turns", []) if score else []
            trace = turn_trace(s.store.get("jutul/trace_db"))
            replies = s.store.get("jutul/turn_replies") or []
            for t in graded:
                i = t["turn"] - 1
                tr = trace[i] if i < len(trace) else {}
                yield {
                    "model": log.eval.model.split("/")[-1],
                    "harness": log.eval.task_args.get("harness"),
                    "session": s.metadata["dataset"],
                    "epoch": epoch,
                    "turn": t["turn"],
                    "turns": len(graded),
                    "id": t["id"],
                    "tier": t["tier"],
                    "correct": t["correct"],
                    "reason": t["reason"],
                    "ended": i >= len(replies) or replies[i].startswith("[eval-error]"),
                    "error": next((r for r in replies if r.startswith("[eval-error]")), "")[:120],
                    "peak": tr.get("peak", 0),
                    "input": tr.get("input", 0),
                    "compactions": tr.get("compactions", 0),
                    "tools": tr.get("tools", 0),
                }


def single_turn(baseline: str, tag: str, grader) -> dict:
    """Per (model, harness): per-question accuracy when each question is asked alone."""
    table = []
    skip = (
        contaminated(baseline) | contaminated(tag) | infrastructure(baseline) | infrastructure(tag)
    )
    for path in tagged_logs(baseline) + tagged_logs(tag):
        if read_eval_log(str(path), header_only=True).eval.task_args.get("suite") == "session":
            continue
        table += list(rows([path], grader, skip))
    groups = defaultdict(list)
    for r in table:
        groups[(r["model"].split("/", 1)[-1], r["harness"])].append(r)
    return {k: per_question(v) for k, v in groups.items()}, table


def summarise(turns: list[dict], alone: dict, rng: random.Random) -> dict:
    out = {}
    for model in sorted({r["model"] for r in turns}):
        for h in HARNESSES:
            rs = [r for r in turns if r["model"] == model and r["harness"] == h]
            if not rs:
                continue
            single = alone.get((model, h), {})
            in_session = per_question(rs)
            # Compare on the questions that were also asked alone.
            if single and any(q in single for q in in_session):
                in_session = {q: v for q, v in in_session.items() if q in single}
            sessions = defaultdict(list)
            for r in rs:
                sessions[(r["session"], r["epoch"])].append(r)
            last = [max(v, key=lambda r: r["turn"]) for v in sessions.values()]
            out[f"{model} | {h}"] = {
                "sessions": len(sessions),
                "questions": len(in_session),
                "accuracy_in_session": statistics.fmean(in_session.values()),
                "ci95": bootstrap_ci(list(in_session.values()), rng),
                "accuracy_alone_same_questions": statistics.fmean(
                    [single[q] for q in in_session if q in single]
                )
                if single and any(q in single for q in in_session)
                else None,
                "session_vs_alone": paired_permutation(single, in_session, rng) if single else None,
                "sessions_ended_early": sum(any(r["ended"] for r in v) for v in sessions.values()),
                "median_final_prompt": statistics.median(r["peak"] for r in last),
                "max_prompt": max(r["peak"] for r in rs),
                "compactions": sum(r["compactions"] for r in rs),
                "sessions_with_compaction": sum(
                    any(r["compactions"] for r in v) for v in sessions.values()
                ),
                "total_input_tokens": sum(r["input"] for r in rs),
                "accuracy_by_half": {
                    "first": statistics.fmean(
                        r["correct"] for r in rs if r["turn"] <= (r["turns"] + 1) // 2
                    ),
                    "second": statistics.fmean(
                        r["correct"] for r in rs if r["turn"] > (r["turns"] + 1) // 2
                    ),
                },
            }
    return out


def plot(turns: list[dict], summary: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8f8e89",
            "axes.labelcolor": "#52514e",
            "xtick.color": "#52514e",
            "ytick.color": "#52514e",
            "axes.grid": True,
            "grid.color": "#e6e5e1",
            "grid.linewidth": 0.8,
        }
    )
    model = "Qwen3.8-27B-FP8"
    harnesses = [h for h in HARNESSES if f"{model} | {h}" in summary]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))

    # Left: accuracy alone vs in a session, one row per harness.
    for y, h in enumerate(reversed(harnesses)):
        s = summary[f"{model} | {h}"]
        alone, together = s["accuracy_alone_same_questions"], s["accuracy_in_session"]
        if alone is not None:
            left.plot([alone, together], [y, y], color="#d8d7d2", lw=3, zorder=1)
            left.scatter([alone], [y], s=70, facecolor="white", edgecolor=COLORS[h], lw=2, zorder=2)
        left.scatter([together], [y], s=70, color=COLORS[h], edgecolor="white", lw=1.5, zorder=3)
    left.set_yticks(range(len(harnesses)), [NAMES[h] for h in reversed(harnesses)])
    left.set_xlim(0.0, 1.02)
    left.set_xlabel("Accuracy (open: asked alone, filled: in a session)")
    left.grid(axis="y", visible=False)

    # Right: how large the prompt is at each turn of the 11-question sessions.
    long = [r for r in turns if r["model"] == model and r["turns"] == 11 and not r["ended"]]
    for h in harnesses:
        by_turn = defaultdict(list)
        for r in long:
            if r["harness"] == h:
                by_turn[r["turn"]].append(r["peak"] / 1000)
        if not by_turn:
            continue
        xs = sorted(by_turn)
        ys = [statistics.median(by_turn[x]) for x in xs]
        right.plot(xs, ys, color=COLORS[h], lw=2, marker="o", ms=4)
        right.annotate(
            NAMES[h],
            (xs[-1], ys[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color="#52514e",
            fontsize=9,
        )
    right.set_xlabel("Question number in the session (11-question sessions)")
    right.set_ylabel("Largest prompt in that turn (k tokens)")
    right.set_xlim(0.5, 13.5)
    right.set_ylim(bottom=0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"sessions.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--baseline", default="main-v1", help="Tag of the single-turn runs")
    args = parser.parse_args()
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    grader = load_grader()
    paths = tagged_logs(args.tag)
    turns = list(session_rows(paths))
    alone, table = single_turn(args.baseline, args.tag, grader)
    if turns:
        with open(out / "session_turns.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(turns[0]))
            writer.writeheader()
            writer.writerows(turns)
    summary = {"sessions": summarise(turns, alone, rng)}
    # The data map alone, asked one question at a time, against H1 and H2.
    single = {}
    for (model, h), acc in alone.items():
        if (model, "H1-map") not in alone or h not in ("H1", "H2", "H1-map"):
            continue
        runs = [r for r in table if r["model"].split("/", 1)[-1] == model and r["harness"] == h]
        single[f"{model} | {h}"] = {
            "questions": len(acc),
            "runs": len(runs),
            "accuracy": statistics.fmean(acc.values()),
            "ci95": bootstrap_ci(list(acc.values()), rng),
            "median_input_tokens": statistics.median(r["input"] for r in runs),
        }
        if h != "H1-map":
            single[f"{model} | H1-map vs {h}"] = paired_permutation(
                acc, alone[(model, "H1-map")], rng
            )
    summary["data_map_single_turn"] = single
    (out / "sessions.json").write_text(json.dumps(summary, indent=1))
    if turns:
        plot(turns, summary["sessions"], out)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
