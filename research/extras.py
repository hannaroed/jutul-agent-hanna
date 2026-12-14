"""Analysis of the experiments added after supervisor meeting 4.

    uv run --no-sync python research/extras.py typos
    uv run --no-sync python research/extras.py construct

typos: accuracy on the 40 questions with typing errors (tag typos-v1) against the
same model and harness on the clean questions (research/results/main-v1/runs.csv),
question by question with the sign-flip permutation test.

construct: share of model-construction tasks solved (every check passes) and the
share of individual checks passed, per model and harness (tag construct-v1), and
which checks fail most.
"""

from __future__ import annotations

import csv
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import (
    OUT,
    contaminated,
    infrastructure,
    load_grader,
    paired_permutation,
    per_question,
    rows,
    tagged_logs,
)
from inspect_ai.log import read_eval_log

# Tags of the runs to analyse; REPORT_VERSION=v3 reads the rerun on Makker 0.5.0.
_V = __import__("os").environ.get("REPORT_VERSION", "v1")
MAIN, TYPOS, CONSTRUCT = f"main-{_V}", f"typos-{_V}", f"construct-{_V}"


def typos() -> None:
    clean = defaultdict(list)
    for r in csv.DictReader((OUT / MAIN / "runs.csv").read_text().splitlines()):
        clean[(r["model"], r["harness"])].append(
            {"id": r["id"], "correct": r["correct"] == "True", "tier": r["tier"]}
        )
    skip = contaminated(TYPOS) | infrastructure(TYPOS)
    table = list(rows(tagged_logs(TYPOS), load_grader(), exclude=skip))
    noisy = defaultdict(list)
    for r in table:
        noisy[(r["model"], r["harness"])].append(r)
    rng = random.Random(20261115)
    out = {}
    for key in sorted(noisy):
        a, b = per_question(clean[key]), per_question(noisy[key])
        test = paired_permutation(a, b, rng)
        tiers = {}
        for tier in ("easy", "medium", "hard"):
            qs = {r["id"] for r in noisy[key] if r["tier"] == tier}
            if qs:
                tiers[tier] = (
                    round(statistics.fmean(a[q] for q in qs if q in a), 2),
                    round(statistics.fmean(b[q] for q in qs), 2),
                )
        out[" | ".join(key)] = {
            "runs": len(noisy[key]),
            "clean": round(statistics.fmean(a[q] for q in b if q in a), 3),
            "typos": round(statistics.fmean(b.values()), 3),
            "diff": round(test.get("mean_difference", float("nan")), 3),
            "p": round(test.get("p", float("nan")), 3),
            "by_tier_clean_typos": tiers,
            "errors": sum(1 for r in noisy[key] if r["why"].startswith("error")),
            "median_input": statistics.median(r["input"] for r in noisy[key]),
            "clean_median_input": statistics.median(
                int(r["input"])
                for r in csv.DictReader((OUT / MAIN / "runs.csv").read_text().splitlines())
                if (r["model"], r["harness"]) == key
            ),
        }
        print(key, out[" | ".join(key)])
    folder = OUT / TYPOS
    folder.mkdir(exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(out, indent=2))
    with open(folder / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


def construct() -> None:
    runs = []
    skip = infrastructure(CONSTRUCT)
    for path in tagged_logs(CONSTRUCT):
        log = read_eval_log(str(path))
        for s in log.samples or []:
            if (path.name, s.id, s.epoch) in skip:
                continue
            sc = (s.scores or {}).get("construct_checks")
            meta = sc.metadata if sc and sc.metadata else {}
            checks = meta.get("checks", {})
            runs.append(
                {
                    "model": log.eval.model.removeprefix("openai-api/").split("/", 1)[-1],
                    "harness": log.eval.task_args.get("harness"),
                    "id": s.id,
                    "tier": s.metadata.get("tier"),
                    "solved": bool(sc and sc.value == "C"),
                    "share": meta.get("share", 0.0),
                    "failed": [k for k, v in checks.items() if not v] if checks else ["no result"],
                    "error": bool(s.error),
                    "tools": int((s.scores or {}).get("tool_call_count").value)
                    if (s.scores or {}).get("tool_call_count")
                    else 0,
                    "minutes": round((s.total_time or 0) / 60, 1),
                }
            )
    out = {}
    groups = defaultdict(list)
    for r in runs:
        groups[(r["model"], r["harness"])].append(r)
    for key in sorted(groups):
        g = groups[key]
        per_task = defaultdict(list)
        for r in g:
            per_task[r["id"]].append(r["solved"])
        out[" | ".join(key)] = {
            "runs": len(g),
            "solved": round(statistics.fmean(r["solved"] for r in g), 3),
            "checks_passed": round(statistics.fmean(r["share"] for r in g), 3),
            "per_task": {t: f"{sum(v)}/{len(v)}" for t, v in sorted(per_task.items())},
            "failed_checks": Counter(c for r in g for c in r["failed"]).most_common(8),
            "median_tools": statistics.median(r["tools"] for r in g),
            "median_minutes": statistics.median(r["minutes"] for r in g),
        }
        print(key, json.dumps(out[" | ".join(key)]))
    folder = OUT / CONSTRUCT
    folder.mkdir(exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(out, indent=2))
    (folder / "runs.json").write_text(json.dumps(runs, indent=2))


if __name__ == "__main__":
    {"typos": typos, "construct": construct}[sys.argv[1]]()
