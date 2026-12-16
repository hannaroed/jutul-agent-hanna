"""Analyse a tagged set of sim_qa runs: accuracy, tokens and the paired tests.

    uv run --no-sync --with matplotlib python research/analyze.py --tag main-v1

Reads every sim_qa eval log carrying the tag, regrades each saved final reply
with the bench grader (`--grader` to use another version, e.g. the bench-v1
snapshot), leaves out runs listed by research/contamination.py, and writes
per-run rows, accuracy with 95% bootstrap intervals over questions, paired
permutation tests and the figures to research/results/<tag>/.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import random
import sqlite3
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from inspect_ai.log import read_eval_log

REPO = Path(__file__).resolve().parents[1]
# Eval logs (Git-ignored). REPORT_LOG_DIR reads another folder, e.g. the logs of the
# jutul-agent runs behind tag report-v1 (.jutul-agent/idun/eval-logs in that checkout).
LOG_DIR = Path(os.environ.get("REPORT_LOG_DIR") or REPO / ".makker" / "idun" / "eval-logs")
GRADER = REPO / "bench" / "grader.py"
OUT = Path(__file__).resolve().parent / "results"
HARNESSES = ["H0", "H1", "H2", "H2-noskill", "H2-nobudget"]
TIERS = ["easy", "medium", "hard"]
RESAMPLES = 10_000


def tagged_logs(tag: str) -> list[Path]:
    paths = []
    for path in sorted(LOG_DIR.glob("*.eval")):
        log = read_eval_log(str(path), header_only=True)
        if tag in (log.eval.tags or []):
            paths.append(path)
    return paths


def contaminated(tag: str) -> set[tuple[str, str]]:
    """(log file, sample id) of runs listed by research/contamination.py."""
    path = OUT / tag / "contaminated.json"
    if not path.exists():
        return set()
    return {(r["log"], r["id"]) for r in json.loads(path.read_text())}


def infrastructure(tag: str) -> set[tuple[str, str, int]]:
    """(log file, sample id, epoch) of runs that failed on the server connection
    before the agent did anything; they are excluded and rerun."""
    path = OUT / tag / "infrastructure.json"
    if not path.exists():
        return set()
    return {(r["log"], r["id"], r["epoch"]) for r in json.loads(path.read_text())}


def load_grader(path: Path = GRADER):
    spec = importlib.util.spec_from_file_location(f"grader_{abs(hash(str(path)))}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


_SESSION_GRADER = None


def session_turns(sample, grader=None) -> list[dict]:
    """The answers of a multi-question session, graded again with the bench grader.

    The scorer stored a grade per answer when the session ran, with the grader of
    that day. Grading the stored answers again keeps the long sessions on the same
    grader as the single questions, which `grade` regrades too (grader v1.2 reads
    unit spellings that made correct answers count as wrong).
    """
    global _SESSION_GRADER
    score = (sample.scores or {}).get("session_answers")
    turns = (score.metadata or {}).get("turns", []) if score else []
    if not turns:
        return []
    if grader is None:
        _SESSION_GRADER = _SESSION_GRADER or load_grader()
        grader = _SESSION_GRADER
    questions = sample.metadata["questions"]
    out = []
    for t in turns:
        q = questions[t["turn"] - 1]
        if q["id"] != t["id"]:
            raise ValueError(f"turn {t['turn']} is {t['id']}, the session asked {q['id']}")
        if t["answer"] is None:  # no answer to grade, e.g. after the session ended
            out.append(t)
            continue
        result = grader.grade(t["answer"], q["oracle"], q["answer_spec"])
        out.append({**t, "correct": result.correct, "reason": result.reason})
    return out


def grade(grader, sample) -> tuple[bool, str]:
    """Correctness of a saved final reply; a sample that errored is incorrect."""
    if sample.error:
        message = sample.error.message
        marker = next(
            (m for m in ("ContextWindowExceeded", "CancelledError") if m in message), None
        )
        return False, "error: " + (marker or " ".join(message.split())[:60])
    text = sample.output.completion if sample.output else ""
    result = grader.grade(
        grader.parse_answer(text or ""), sample.metadata["oracle"], sample.metadata["answer_spec"]
    )
    return result.correct, result.reason


def trace_tokens(sample) -> dict:
    """Token use from the session trace (model_usage events; input includes cached)."""
    db = sample.store.get("jutul/trace_db")
    if not db or not Path(db).exists():
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    query = "select payload_json from events where kind = 'model_usage'"
    usage = [json.loads(p) for (p,) in con.execute(query)]
    con.close()
    return {
        "input": sum(u.get("input_tokens") or 0 for u in usage),
        "cached": sum((u.get("input_token_details") or {}).get("cache_read") or 0 for u in usage),
        "output": sum(u.get("output_tokens") or 0 for u in usage),
        "peak_input": max((u.get("input_tokens") or 0 for u in usage), default=0),
    }


def rows(paths: list[Path], grader, exclude: set | None = None):
    """One row per run: condition, question, correctness and cost."""
    for path in paths:
        log = read_eval_log(str(path))
        for s in log.samples or []:
            if exclude and ((path.name, s.id) in exclude or (path.name, s.id, s.epoch) in exclude):
                continue
            correct, why = grade(grader, s)
            answer = (s.scores or {}).get("bench_answer")
            calls = (s.scores or {}).get("tool_call_count")
            tokens = trace_tokens(s)
            yield {
                "model": log.eval.model.removeprefix("openai-api/").split("/", 1)[-1],
                "harness": log.eval.task_args.get("harness", "H1"),
                "id": s.id,
                "tier": s.metadata.get("tier"),
                "correct": correct,
                "answer": answer.answer if answer else None,
                "why": why,
                "input": tokens.get("input", 0),
                "cached": tokens.get("cached", 0),
                "output": tokens.get("output", 0),
                "peak": tokens.get("peak_input", 0),
                "tools": int(calls.value) if calls else 0,
                "time_s": round(s.total_time or 0),
            }


def per_question(runs: list[dict]) -> dict[str, float]:
    """Accuracy per question, repeats averaged within the question first."""
    by_q = defaultdict(list)
    for r in runs:
        by_q[r["id"]].append(1.0 if r["correct"] else 0.0)
    return {q: statistics.fmean(v) for q, v in by_q.items()}


def bootstrap_ci(values: list[float], rng: random.Random) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(RESAMPLES))
    return means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]


def paired_permutation(a: dict[str, float], b: dict[str, float], rng: random.Random) -> dict:
    """Two-sided sign-flip test on per-question accuracy differences (b - a)."""
    shared = sorted(set(a) & set(b))
    diffs = [b[q] - a[q] for q in shared]
    if not diffs:
        return {"n": 0}
    observed = statistics.fmean(diffs)
    extreme = sum(
        abs(statistics.fmean([d if rng.random() < 0.5 else -d for d in diffs]))
        >= abs(observed) - 1e-12
        for _ in range(RESAMPLES)
    )
    return {"n": len(shared), "mean_difference": observed, "p": (extreme + 1) / (RESAMPLES + 1)}


SIZES = ["small", "standard", "large"]
# Qwen3.8-27B's context window (NTNU model table). A run that overflowed had a
# prompt of at least this size; its recorded peak is only the last request that fit.
WINDOW_TOKENS = 262_144


def overflowed(run: dict) -> bool:
    return "ContextWindowExceeded" in run["why"]


def peak(run: dict) -> int:
    return WINDOW_TOKENS if overflowed(run) else run["peak"]


def scale_summary(table: list[dict], rng: random.Random) -> dict:
    """RQ3: accuracy and context size per (output size, harness), scale suite only."""
    out = {}
    for size in SIZES:
        for harness in HARNESSES:
            runs = [
                r for r in table if r["id"].startswith(f"scale-{size}-") and r["harness"] == harness
            ]
            if not runs:
                continue
            pq = per_question(runs)
            out[f"{size} | {harness}"] = {
                "runs": len(runs),
                "accuracy": statistics.fmean(pq.values()),
                "ci95": bootstrap_ci(list(pq.values()), rng),
                "median_input_tokens": statistics.median(r["input"] for r in runs),
                "median_peak_prompt": statistics.median(peak(r) for r in runs),
                "median_peak_fitted": statistics.median(
                    [r["peak"] for r in runs if not overflowed(r)] or [0]
                ),
                "overflows": sum(overflowed(r) for r in runs),
                "errors": sum(r["why"].startswith("error") for r in runs),
            }
    return out


def summarise(table: list[dict], rng: random.Random) -> dict:
    scale = scale_summary(table, rng)
    table = [r for r in table if not r["id"].startswith("scale-")]
    groups = defaultdict(list)
    for r in table:
        groups[(r["model"], r["harness"])].append(r)
    summary = {}
    for (model, harness), runs in sorted(groups.items()):
        pq = per_question(runs)
        entry = {
            "questions": len(pq),
            "runs": len(runs),
            "accuracy": statistics.fmean(pq.values()),
            "ci95": bootstrap_ci(list(pq.values()), rng),
            "median_input_tokens": statistics.median(r["input"] for r in runs),
            "median_tool_calls": statistics.median(r["tools"] for r in runs),
            "errors": sum(r["why"].startswith("error") for r in runs),
        }
        for tier in TIERS:
            tq = per_question([r for r in runs if r["tier"] == tier])
            entry[tier] = statistics.fmean(tq.values()) if tq else None
            entry[f"{tier}_ci95"] = bootstrap_ci(list(tq.values()), rng)
        summary[f"{model} | {harness}"] = entry
    tests = {}
    for model in sorted({r["model"] for r in table}):
        acc = {h: per_question([r for r in groups[(model, h)]]) for h in HARNESSES}
        for a, b in (("H1", "H2"), ("H0", "H1"), ("H2", "H2-noskill"), ("H2", "H2-nobudget")):
            if acc[a] and acc[b]:
                # Each test draws from its own seed, so adding a model or a condition
                # does not change the p-values of the others.
                name = f"{model}: {b} vs {a}"
                tests[name] = paired_permutation(acc[a], acc[b], random.Random(name))
    return {"conditions": summary, "tests": tests, "scale": scale}


def plot(summary: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "legend.labelcolor": "black",
            "axes.grid": True,
            "grid.color": "#e6e5e1",
            "grid.linewidth": 0.8,
        }
    )
    conds = summary["conditions"]
    models = sorted({k.split(" | ")[0] for k in conds}, key=_model_order)
    harnesses = [h for h in ("H0", "H1", "H2") if any(k.endswith(f"| {h}") for k in conds)]
    # Validated categorical slots (dataviz reference palette): H1 blue, H2 orange, H0 aqua;
    # every series is also labelled directly.
    colors = {"H1": "#2a78d6", "H2": "#eb6834", "H0": "#1baf7a"}
    names = {"H0": "H0 minimal", "H1": "H1 default", "H2": "H2 budgeted"}

    # Figure 1, the overview: one row per model, accuracy on the left and token
    # cost on the right, three dots per row (one per harness).
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 0.45 * len(models) + 1.0), sharey=True)
    rows = list(range(len(models)))[::-1]  # strongest model at the bottom
    for y, model in zip(rows, models, strict=True):
        pts = {h: conds[f"{model} | {h}"] for h in harnesses if f"{model} | {h}" in conds}
        for ax, key, scale in ((left, "accuracy", 1), (right, "median_input_tokens", 1000)):
            xs = [pts[h][key] / scale for h in pts]
            ax.plot([min(xs), max(xs)], [y, y], color="#d6d5d0", lw=2, zorder=1)
            for h, e in pts.items():
                ax.scatter(
                    e[key] / scale,
                    y,
                    s=70,
                    color=colors[h],
                    zorder=3,
                    edgecolor="white",
                    linewidth=1.5,
                    label=names[h] if y == rows[0] else None,
                )
    left.set_yticks(rows, [_short(m).replace("-instant", ", no reasoning") for m in models])
    left.set_xlim(0.5, 1.02)
    left.set_xlabel("Accuracy (share of 40 questions correct)")
    right.set_xlim(0, 300)
    right.set_xlabel("Median input tokens per question (thousands)")
    for ax in (left, right):
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    handles, labels = left.get_legend_handles_labels()
    order = [labels.index(names[h]) for h in harnesses]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        frameon=False,
        loc="upper center",
        ncol=len(harnesses),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "overview.pdf")
    fig.savefig(out / "overview.png", dpi=200)

    # Appendix: accuracy by tier, one panel per model, bars per harness.
    fig, axes = plt.subplots(
        1, len(models), figsize=(3.4 * len(models), 3.2), sharey=True, squeeze=False
    )
    for ax, model in zip(axes[0], models, strict=True):
        for j, h in enumerate(harnesses):
            e = conds.get(f"{model} | {h}")
            if not e:
                continue
            xs = [i + (j - (len(harnesses) - 1) / 2) * 0.27 for i in range(len(TIERS))]
            ys = [e[t] if e[t] is not None else float("nan") for t in TIERS]
            ax.bar(xs, ys, 0.25, color=colors[h], label=names[h])
        ax.set_xticks(range(len(TIERS)), TIERS)
        ax.set_title(_short(model).replace("-instant", ", no reasoning"), fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Accuracy")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=len(harnesses))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "accuracy_by_tier.pdf")
    fig.savefig(out / "accuracy_by_tier.png", dpi=200)

    # Figure 2 (RQ3): accuracy and context size against output size, per harness.
    scale = summary["scale"]
    if not scale:
        return
    cells = {"small": 1250, "standard": 5000, "large": 20000}
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.3))
    for h in harnesses:
        pts = [(cells[z], scale[f"{z} | {h}"]) for z in SIZES if f"{z} | {h}" in scale]
        if not pts:
            continue
        xs = [x for x, _ in pts]
        left.plot(xs, [e["accuracy"] for _, e in pts], marker="o", ms=7, lw=2, color=colors[h])
        left.annotate(
            names[h],
            (xs[-1], pts[-1][1]["accuracy"]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color="#52514e",
        )
        # How often the context overflowed: the runs that fitted are a biased
        # sample (the ones that printed little), so their prompt size would mislead.
        shares = [e["overflows"] / e["runs"] for _, e in pts]
        right.plot(xs, shares, marker="o", ms=7, lw=2, color=colors[h])
        if any(shares):
            right.annotate(
                names[h],
                (xs[-1], shares[-1]),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                color="#52514e",
            )
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xticks(list(cells.values()), ["1,250", "5,000", "20,000"])
        ax.minorticks_off()
        ax.set_xlim(900, 60000)
        ax.set_xlabel("Cells in the saved output")
        ax.grid(axis="x", visible=False)
    left.set_ylim(0, 1.05)
    left.set_ylabel("Accuracy")
    never = [
        names[h].split()[0]
        for h in harnesses
        if all(not scale[f"{z} | {h}"]["overflows"] for z in SIZES if f"{z} | {h}" in scale)
    ]
    if never:
        right.annotate(
            f"{', '.join(never)}: none",
            (cells["large"], 0),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color="#52514e",
        )
    right.set_ylim(-0.02, 0.5)
    right.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    right.set_ylabel("Runs that overflowed")
    fig.tight_layout()
    fig.savefig(out / "scaling.pdf")
    fig.savefig(out / "scaling.png", dpi=200)


def _model_order(model: str) -> tuple[int, str]:
    # The open models first, then OpenAI's: the older open one, then the frontier pair.
    for i, key in enumerate(("Qwen", "Mistral", "Kimi", "gpt-oss", "gpt-6-luna", "gpt-6.2-sol")):
        if key in model:
            return i, model
    return 9, model


FRONTIER_NAMES = {"gpt-6-luna": "GPT-6 Luna", "gpt-6.2-sol": "GPT-6.2 Sol"}


def _short(model: str) -> str:
    name = model.split("/")[-1].replace("-FP8", "")
    return FRONTIER_NAMES.get(name, name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tag", required=True)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--grader",
        type=Path,
        default=GRADER,
        help="Grader file to regrade with (default bench/grader.py, v1.1)",
    )
    parser.add_argument("--out", help="Results folder name (default: the tag)")
    args = parser.parse_args()
    out = OUT / (args.out or args.tag)
    out.mkdir(parents=True, exist_ok=True)
    grader = load_grader(args.grader)
    table = list(
        rows(
            tagged_logs(args.tag), grader, exclude=contaminated(args.tag) | infrastructure(args.tag)
        )
    )
    with open(out / "runs.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    summary = summarise(table, random.Random(20261025))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for key, e in summary["conditions"].items():
        lo, hi = e["ci95"]
        print(
            f"{key:48s} {e['accuracy']:.2f} [{lo:.2f}, {hi:.2f}]  n={e['questions']}  "
            f"tokens {e['median_input_tokens']:,.0f}  errors {e['errors']}"
        )
    for key, e in summary["scale"].items():
        print(
            f"scale {key:42s} {e['accuracy']:.2f}  "
            f"peak prompt {e['median_peak_prompt']:,.0f}  errors {e['errors']}"
        )
    for key, t in summary["tests"].items():
        if t["n"]:
            print(f"{key:48s} diff {t['mean_difference']:+.3f}  p={t['p']:.4f}  n={t['n']}")
    if not args.no_plots:
        plot(summary, out)


if __name__ == "__main__":
    main()
