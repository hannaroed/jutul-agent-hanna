"""Session-level comparison of long-session conditions, and the rerun check.

    uv run --no-sync python research/session_level.py

The permutation test in marathon.py treats the 40 questions as independent, but
in a long session they are not: a wrong assumption made early (say, which saved
state is the initial one) is reused in later questions, so whole sessions vary
together. Rerunning a condition shows how large this is. This script therefore
tests at the level of sessions. The unit is one session's accuracy; within each
dataset order, sessions of the two conditions swap labels, and every such split
is enumerated, so p is exact. With one session per order and condition the
smallest attainable p is 2/32.

Runs of a condition can be pooled across tags (the original run and the rerun):
a condition's value for an order is then the mean of its sessions in that order.
Writes results/session-level/session_level.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import OUT, tagged_logs
from inspect_ai.log import read_eval_log

QWEN = "Qwen3.8-27B-FP8"
INSTANT = QWEN + "-instant"
# REPORT_VERSION=v3 reads the rerun on Makker 0.5.0 (no separate replicate tag there).
_V = __import__("os").environ.get("REPORT_VERSION", "v1")
ORIGINAL, EXTENSION = f"reactive-{_V}", f"extension-{_V}"
RERUN = "replicate-v1" if _V == "v1" else ""
BOTH = (ORIGINAL, RERUN)
# H1 also has sessions under the extension tag: orders 4 and 5 on the larger models,
# run next to the sub-agent there. They only enter comparisons that have those orders.
H1_ALL = (ORIGINAL, RERUN, EXTENSION)

# (label, condition A, tags of A, condition B, tags of B); the difference is B - A.
CONTRASTS = [
    ("H1 vs masking, original run", "H1", (ORIGINAL,), "H1-mask", (ORIGINAL,)),
    ("H1 vs masking, rerun", "H1", (RERUN,), "H1-mask", (RERUN,)),
    ("H1 vs masking, both runs", "H1", BOTH, "H1-mask", BOTH),
    ("masking, original vs rerun", "H1-mask", (ORIGINAL,), "H1-mask", (RERUN,)),
    ("H1, original vs rerun", "H1", (ORIGINAL,), "H1", (RERUN,)),
    ("masking vs data map", "H1-mask", BOTH, "H1-map", (ORIGINAL,)),
    ("H1 vs data map", "H1", BOTH, "H1-map", (ORIGINAL,)),
    ("data map vs data map + masking", "H1-map", (ORIGINAL,), "H1-map-mask", (ORIGINAL,)),
    ("masking vs masking, keep 8", "H1-mask", BOTH, "H1-mask-keep8", (EXTENSION,)),
    ("masking vs masking, file reference", "H1-mask", BOTH, "H1-mask-ref", (EXTENSION,)),
    ("H1 vs masking, keep 8", "H1", BOTH, "H1-mask-keep8", (EXTENSION,)),
    ("H1 vs masking, file reference", "H1", BOTH, "H1-mask-ref", (EXTENSION,)),
    ("H1 vs sub-agent", "H1", H1_ALL, "H1-sub", (EXTENSION,)),
    ("data map vs data map + sub-agent", "H1-map", (ORIGINAL,), "H1-map-sub", (EXTENSION,)),
    ("H1 vs data map + sub-agent", "H1", H1_ALL, "H1-map-sub", (EXTENSION,)),
    ("masking vs sub-agent", "H1-mask", BOTH, "H1-sub", (EXTENSION,)),
    ("masking vs data map + sub-agent", "H1-mask", BOTH, "H1-map-sub", (EXTENSION,)),
    ("sub-agent vs data map + sub-agent", "H1-sub", (EXTENSION,), "H1-map-sub", (EXTENSION,)),
    ("H1 vs H2", "H1", BOTH, "H2", (ORIGINAL,)),
]


def session_accuracies(tags: tuple[str, ...]) -> list[dict]:
    """One record per long session: tag, model, condition, order and accuracy."""
    out = []
    for tag in dict.fromkeys(tags):
        for path in tagged_logs(tag):
            log = read_eval_log(str(path))
            args = log.eval.task_args
            if args.get("suite") != "marathon":
                continue
            for sample in log.samples or []:
                score = (sample.scores or {}).get("session_answers")
                turns = (score.metadata or {}).get("turns", []) if score else []
                if not turns:
                    continue
                out.append(
                    {
                        "tag": tag,
                        "model": log.eval.model.split("/")[-1],
                        "harness": args.get("harness"),
                        "order": int(args.get("order") or 0),
                        "accuracy": sum(bool(t["correct"]) for t in turns) / len(turns),
                    }
                )
    return out


def _by_order(sessions: list[dict], model: str, harness: str, tags) -> dict[int, list[float]]:
    out: dict[int, list[float]] = defaultdict(list)
    for s in sessions:
        if s["model"] == model and s["harness"] == harness and s["tag"] in tags:
            out[s["order"]].append(s["accuracy"])
    return out


def _difference(a: dict, b: dict, orders: list[int]) -> float:
    return statistics.fmean(statistics.fmean(b[o]) - statistics.fmean(a[o]) for o in orders)


def session_test(a: dict[int, list[float]], b: dict[int, list[float]]) -> dict | None:
    """Exact two-sided test that swaps whole sessions within each order."""
    orders = sorted(set(a) & set(b))
    if not orders:
        return None
    observed = _difference(a, b, orders)
    splits = []
    for o in orders:
        pool = a[o] + b[o]
        splits.append(
            [
                (
                    [pool[i] for i in idx],
                    [pool[i] for i in range(len(pool)) if i not in idx],
                )
                for idx in itertools.combinations(range(len(pool)), len(a[o]))
            ]
        )
    total = 0
    extreme = 0
    for choice in itertools.product(*splits):
        a2 = {o: c[0] for o, c in zip(orders, choice, strict=True)}
        b2 = {o: c[1] for o, c in zip(orders, choice, strict=True)}
        total += 1
        extreme += abs(_difference(a2, b2, orders)) >= abs(observed) - 1e-12
    assert total == math.prod(comb(len(a[o]) + len(b[o]), len(a[o])) for o in orders)
    flat_a = [x for o in orders for x in a[o]]
    flat_b = [x for o in orders for x in b[o]]
    return {
        "difference": round(observed, 4),
        "p": round(extreme / total, 4),
        "orders": len(orders),
        "sessions": [len(flat_a), len(flat_b)],
        "mean": [round(statistics.fmean(flat_a), 4), round(statistics.fmean(flat_b), 4)],
        "range": [[min(flat_a), max(flat_a)], [min(flat_b), max(flat_b)]],
        "b_lower_in_orders": sum(statistics.fmean(b[o]) < statistics.fmean(a[o]) for o in orders),
        "b_higher_in_orders": sum(statistics.fmean(b[o]) > statistics.fmean(a[o]) for o in orders),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", default=[QWEN, INSTANT, "Kimi-K2.6", "Mistral-Medium-3.5-128B"]
    )
    args = parser.parse_args()
    sessions = session_accuracies(tuple(t for t in (ORIGINAL, EXTENSION, RERUN) if t))
    out: dict[str, dict] = {}
    for model in args.models:
        out[model] = {}
        print(model)
        for label, ha, ta, hb, tb in CONTRASTS:
            result = session_test(
                _by_order(sessions, model, ha, ta), _by_order(sessions, model, hb, tb)
            )
            if result is None:
                continue
            out[model][label] = result
            print(
                f"  {label:38s} {result['mean'][0]:.3f} -> {result['mean'][1]:.3f} "
                f"diff {result['difference']:+.3f} p={result['p']:.3f} "
                f"sessions {result['sessions']} lower/higher in "
                f"{result['b_lower_in_orders']}/{result['b_higher_in_orders']} orders"
            )
    folder = OUT / ("session-level" if _V == "v1" else f"session-level-{_V}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "session_level.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
