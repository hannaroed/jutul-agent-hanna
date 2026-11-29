"""Analyse the marathon sessions: reactive versus preventive context management.

    uv run --no-sync --with matplotlib python research/marathon.py --tag reactive-v1

A marathon asks all 40 core questions in one session (sim_qa suite
"marathon"), dataset by dataset in one of five seeded orders. Per question it
records correctness, its position in the session, the real prompt size and the
cached share, and whether summarisation fired. Per condition it compares
accuracy with the same questions asked alone, tests the planned contrasts
question by question, and fits how the drop against "alone" grows with
position in the session and with prompt size. Writes marathon_turns.csv,
marathon.json and marathon.png/pdf to research/results/<tag>/.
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

import numpy as np
from analyze import OUT, bootstrap_ci, load_grader, paired_permutation, per_question, tagged_logs
from inspect_ai.log import read_eval_log
from sessions import single_turn

CONDITIONS = [
    "H0",
    "H1",
    "H1-mask",
    "H1-summ",
    "H1-mask-summ",
    "H1-map",
    "H1-map-mask",
    "H2",
    "H1-mask-ref",
    "H1-mask-keep8",
    "H1-sub",
    "H1-map-sub",
]
NAMES = {
    "H0": "H0 minimal",
    "H1": "H1 default",
    "H1-mask": "H1 + masking",
    "H1-summ": "H1 + summarisation",
    "H1-mask-summ": "H1 + masking + summ.",
    "H1-map": "H1 + data map",
    "H1-map-mask": "H1 + map + masking",
    "H2": "H2 budgeted",
    "H1-mask-ref": "H1 + recoverable masking",
    "H1-mask-keep8": "H1 + masking, keep 8",
    "H1-sub": "H1 sub-agent per question",
    "H1-map-sub": "H1 + map, sub-agent per question",
}
# Planned contrasts (a, b): does b beat a?
CONTRASTS = [
    ("H1", "H1-mask"),
    ("H1", "H1-summ"),
    ("H1", "H1-mask-summ"),
    ("H1", "H1-map"),
    ("H1-map", "H1-map-mask"),
    ("H1-mask", "H1-map-mask"),
    ("H1-mask", "H1-map"),
    ("H1", "H2"),
    ("H0", "H1"),
    ("H1-mask", "H1-mask-ref"),
    ("H1", "H1-mask-ref"),
    ("H1-mask", "H1-mask-keep8"),
    ("H1", "H1-mask-keep8"),
    ("H1", "H1-sub"),
    ("H1-map", "H1-map-sub"),
    ("H1-sub", "H1-map-sub"),
]
# Single-turn baselines: the reactive mechanisms never fire on one question, so
# a reactive condition's "alone" accuracy is its parent's.
ALONE_AS = {
    "H1-mask": "H1",
    "H1-summ": "H1",
    "H1-mask-summ": "H1",
    "H1-map-mask": "H1-map",
    "H1-mask-ref": "H1",
    "H1-mask-keep8": "H1",
    "H1-sub": "H1",
    "H1-map-sub": "H1-map",
}
BIN = 8  # questions per position bin in the degradation curve


def turn_trace(db: str | None) -> list[dict]:
    """Per user turn: largest real prompt, input and cached tokens, compactions."""
    if not db or not Path(db).exists():
        return []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    events = con.execute("select kind, payload_json from events order by id").fetchall()
    con.close()
    turns: list[dict] = []
    for kind, payload in events:
        if kind == "message_user":
            turns.append({"peak": 0, "input": 0, "cached": 0, "calls": 0, "compactions": 0})
        elif not turns:
            continue
        elif kind == "model_usage":
            usage = json.loads(payload)
            tokens = usage.get("input_tokens") or 0
            turns[-1]["peak"] = max(turns[-1]["peak"], tokens)
            turns[-1]["input"] += tokens
            turns[-1]["cached"] += (usage.get("input_token_details") or {}).get("cache_read") or 0
            turns[-1]["calls"] += 1
        elif kind == "context_compaction":
            turns[-1]["compactions"] += 1
    return turns


def marathon_rows(paths: list[Path]):
    """One row per question asked in a marathon."""
    for path in paths:
        log = read_eval_log(str(path))
        if log.eval.task_args.get("suite") != "marathon":
            continue
        for s in log.samples or []:
            score = (s.scores or {}).get("session_answers")
            graded = (score.metadata or {}).get("turns", []) if score else []
            questions = s.metadata["questions"]
            trace = turn_trace(s.store.get("jutul/trace_db"))
            replies = s.store.get("jutul/turn_replies") or []
            for t in graded:
                i = t["turn"] - 1
                tr = trace[i] if i < len(trace) else {}
                yield {
                    "model": log.eval.model.split("/")[-1],
                    "harness": log.eval.task_args.get("harness"),
                    "order": int(log.eval.task_args.get("order") or 0),
                    "position": t["turn"],
                    "id": t["id"],
                    "dataset": questions[i]["dataset"],
                    "tier": t["tier"],
                    "correct": bool(t["correct"]),
                    "ended": i >= len(replies) or replies[i].startswith("[eval-error]"),
                    "peak": tr.get("peak", 0),
                    "input": tr.get("input", 0),
                    "cached": tr.get("cached", 0),
                    "calls": tr.get("calls", 0),
                    "compactions": tr.get("compactions", 0),
                }


def degradation(rs: list[dict], alone: dict[str, float]) -> dict:
    """Least-squares slopes of (correct - alone accuracy) on position and on prompt size.

    Position is per 10 questions, prompt size per 10k real tokens. Fitted
    jointly, so each slope is the effect with the other held fixed; questions
    that ended the session (no reply) are left out.
    """
    pts = [r for r in rs if r["id"] in alone and not r["ended"] and r["peak"]]
    if len(pts) < 10:
        return {}
    y = np.array([float(r["correct"]) - alone[r["id"]] for r in pts])
    pos = np.array([r["position"] / 10 for r in pts])
    size = np.array([r["peak"] / 10_000 for r in pts])
    out = {"n": len(pts)}
    for name, cols in (
        ("position_only", [pos]),
        ("size_only", [size]),
        ("joint", [pos, size]),
    ):
        x = np.column_stack([np.ones_like(y), *cols])
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        out[name] = [round(float(c), 4) for c in coef[1:]]
    return out


def summarise(rows: list[dict], alone: dict, rng: random.Random) -> dict:
    out = {}
    models = sorted({r["model"] for r in rows})
    for model in models:
        per_cond: dict[str, dict[str, float]] = {}
        for h in CONDITIONS:
            rs = [r for r in rows if r["model"] == model and r["harness"] == h]
            if not rs:
                continue
            pq = per_question(rs)
            per_cond[h] = pq
            single = alone.get((model, ALONE_AS.get(h, h)), {})
            runs = defaultdict(list)
            for r in rs:
                runs[r["order"]].append(r)
            peaks = [max(x["peak"] for x in v) for v in runs.values()]
            total_in = sum(r["input"] for r in rs)
            bins = defaultdict(list)
            for r in rs:
                bins[(r["position"] - 1) // BIN].append(float(r["correct"]))
            out[f"{model} | {h}"] = {
                "marathons": len(runs),
                "accuracy": statistics.fmean(pq.values()),
                "ci95": bootstrap_ci(list(pq.values()), rng),
                "alone": statistics.fmean([single[q] for q in pq if q in single])
                if single
                else None,
                "vs_alone": paired_permutation({q: single[q] for q in pq if q in single}, pq, rng)
                if single
                else None,
                "crashed": sum(any(x["ended"] for x in v) for v in runs.values()),
                "peak_prompt_median": statistics.median(peaks),
                "input_tokens_per_question": total_in / len(rs),
                "cached_share": sum(r["cached"] for r in rs) / total_in if total_in else 0.0,
                "compactions_per_marathon": sum(r["compactions"] for r in rs) / len(runs),
                "by_position": {
                    f"{b * BIN + 1}-{(b + 1) * BIN}": statistics.fmean(v)
                    for b, v in sorted(bins.items())
                },
                "degradation": degradation(rs, single) if single else {},
            }
        out[f"{model} | contrasts"] = {
            f"{a} -> {b}": paired_permutation(per_cond[a], per_cond[b], rng)
            for a, b in CONTRASTS
            if a in per_cond and b in per_cond
        }
    return out


COLORS = {
    "H0": "#1baf7a",
    "H1": "#2a78d6",
    "H1-mask": "#7a5af5",
    "H1-summ": "#c2417d",
    "H1-mask-summ": "#8a8a8a",
    "H1-map": "#eda100",
    "H1-map-mask": "#a86a00",
    "H2": "#eb6834",
    "H1-mask-ref": "#b39ddb",
    "H1-mask-keep8": "#9575cd",
    "H1-sub": "#4db6ac",
    "H1-map-sub": "#00897b",
}


def plot(rows: list[dict], summary: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted({r["model"] for r in rows})
    fig, axes = plt.subplots(len(models), 2, figsize=(11, 3.6 * len(models)), squeeze=False)
    for row, model in zip(axes, models, strict=True):
        ax_acc, ax_ctx = row
        conds = [h for h in CONDITIONS if f"{model} | {h}" in summary]
        for i, h in enumerate(conds):
            s = summary[f"{model} | {h}"]
            lo, hi = s["ci95"]
            ax_acc.barh(i, s["accuracy"], color=COLORS[h], height=0.6)
            ax_acc.plot([lo, hi], [i, i], color="#333", lw=1)
            if s["alone"] is not None:
                ax_acc.plot(s["alone"], i, marker="|", ms=14, color="#333")
        ax_acc.set_yticks(range(len(conds)), [NAMES[h] for h in conds])
        ax_acc.invert_yaxis()
        ax_acc.set_xlim(0, 1)
        ax_acc.set_xlabel("Accuracy in a 40-question session (| = asked alone)")
        ax_acc.set_title(model, loc="left", fontsize=10)
        for h in conds:
            rs = [r for r in rows if r["model"] == model and r["harness"] == h]
            by_pos = defaultdict(list)
            for r in rs:
                if r["peak"]:
                    by_pos[r["position"]].append(r["peak"])
            xs = sorted(by_pos)
            ax_ctx.plot(
                xs,
                [statistics.median(by_pos[x]) / 1000 for x in xs],
                color=COLORS[h],
                lw=2,
                label=NAMES[h],
            )
        ax_ctx.set_xlabel("Question number in the session")
        ax_ctx.set_ylabel("Largest prompt (k tokens)")
        ax_ctx.legend(fontsize=7, frameon=False)
        for ax in row:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="x", color="#ddd", lw=0.5)
    fig.tight_layout()
    fig.savefig(out / "marathon.png", dpi=160)
    fig.savefig(out / "marathon.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--baseline", default="main-v1", help="Tag of the single-turn runs")
    parser.add_argument("--extra-baseline", default="next-v1", help="Single-turn H1-map runs")
    parser.add_argument(
        "--with-tag", action="append", default=[], help="Also include marathons of this tag"
    )
    parser.add_argument("--out", help="Results folder name (default: the tag)")
    args = parser.parse_args()
    rng = random.Random(0)
    grader = load_grader()
    out = OUT / (args.out or args.tag)
    out.mkdir(parents=True, exist_ok=True)

    alone, _ = single_turn(args.baseline, args.extra_baseline, grader)
    paths = tagged_logs(args.tag)
    for extra in args.with_tag:
        paths += [p for p in tagged_logs(extra) if p not in paths]
    rows = list(marathon_rows(paths))
    with open(out / "marathon_turns.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows, alone, rng)
    (out / "marathon.json").write_text(json.dumps(summary, indent=2))
    plot(rows, summary, out)
    for key, s in summary.items():
        if key.endswith("contrasts"):
            print(key)
            for name, c in s.items():
                if c.get("n"):
                    print(f"   {name:24s} diff {c['mean_difference']:+.3f}  p={c['p']:.3f}")
            continue
        alone_txt = f"{s['alone']:.2f}" if s["alone"] is not None else "  - "
        print(
            f"{key:42s} acc {s['accuracy']:.2f} (alone {alone_txt}) n={s['marathons']} "
            f"crashed {s['crashed']} peak {s['peak_prompt_median'] / 1000:.0f}k "
            f"in/q {s['input_tokens_per_question'] / 1000:.0f}k "
            f"cached {s['cached_share']:.0%} compactions {s['compactions_per_marathon']:.1f}"
        )


if __name__ == "__main__":
    main()
