"""Extract every incorrect answer of a tagged run for failure coding.

    uv run --no-sync python research/failures.py --tag main-v1

Writes research/results/<tag>/failures.csv with what a coder needs to assign one
category from bench/ANALYSIS_PLAN.md: the expected and given answers, the error
if the sample errored, the end of the final reply and the last tool calls. The
`category` and `note` columns are left for the coder.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from pathlib import Path

from analyze import OUT, contaminated, grade, load_grader, tagged_logs
from inspect_ai.log import read_eval_log

CATEGORIES = (
    "wrong quantity or definition",
    "unit error",
    "wrong time or region",
    "retrieval failure",
    "arithmetic",
    "hallucinated value",
    "answer format",
    "tool or runtime error",
)


def last_tool_calls(trace_db: str | None, n: int = 3) -> str:
    if not trace_db or not Path(trace_db).exists():
        return ""
    con = sqlite3.connect(f"file:{trace_db}?mode=ro", uri=True)
    rows = con.execute(
        "select payload_json from events where kind = 'tool_call' order by id desc limit ?", (n,)
    ).fetchall()
    con.close()
    calls = [json.loads(p) for (p,) in reversed(rows)]
    return "\n---\n".join(f"{c['name']}: {json.dumps(c['args'])[:600]}" for c in calls)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    fields = [
        "model",
        "suite",
        "harness",
        "id",
        "epoch",
        "tier",
        "expected",
        "answer",
        "grader",
        "error",
        "final_reply_end",
        "last_tool_calls",
        "category",
        "note",
    ]
    n = 0
    skip = contaminated(args.tag)
    # Keep codes already assigned: rerunning must never wipe the coder's work.
    coded = {}
    if (out / "failures.csv").exists():
        with open(out / "failures.csv", newline="") as previous:
            for r in csv.DictReader(previous):
                if r.get("category"):
                    key = (r["model"], r["harness"], r["id"], r["epoch"])
                    coded[key] = (r["category"], r["note"])
    grader = load_grader()
    with open(out / "failures.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for path in tagged_logs(args.tag):
            log = read_eval_log(str(path))
            for s in log.samples or []:
                if (path.name, s.id) in skip:
                    continue
                # Under the current grader (v1.1), as the analysis reports.
                correct, reason = grade(grader, s)
                if correct:
                    continue
                reply = (s.output.completion or "") if s.output else ""
                answer = grader.parse_answer(reply)
                row = {
                    "model": log.eval.model.removeprefix("openai-api/").split("/", 1)[-1],
                    "suite": log.eval.task_args.get("suite", "core"),
                    "harness": log.eval.task_args.get("harness"),
                    "id": s.id,
                    "epoch": next((t for t in log.eval.tags or [] if t.startswith("epoch-")), ""),
                    "tier": s.metadata.get("tier"),
                    "expected": json.dumps(s.metadata.get("oracle")),
                    "answer": json.dumps(answer) if answer else "",
                    "grader": reason,
                    "error": " ".join(s.error.message.split())[:300] if s.error else "",
                    "final_reply_end": reply[-800:],
                    "last_tool_calls": last_tool_calls(s.store.get("jutul/trace_db")),
                }
                key = (row["model"], row["harness"], row["id"], row["epoch"])
                row["category"], row["note"] = coded.get(key, ("", ""))
                writer.writerow(row)
                n += 1
    print(f"{n} incorrect samples -> {out / 'failures.csv'}")


if __name__ == "__main__":
    main()
