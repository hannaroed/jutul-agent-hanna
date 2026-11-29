"""Find runs whose agent looked at the benchmark's own answers.

    uv run --no-sync python research/contamination.py --tag main-v1

Agents with file tools can read any file the user can. A run is contaminated if
any of its tool calls touched the oracles, the answer files, the question files,
the grader, the analysis plan, or the benchmark folder itself. Writes
research/results/<tag>/contaminated.json; the analysis excludes those runs, and
they are rerun once (bench/ANALYSIS_PLAN.md, changes after the freeze).
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path

from analyze import OUT, tagged_logs
from inspect_ai.log import read_eval_log

LEAK = re.compile(
    r"bench/(oracles|questions|questions_scale|construct)\b"
    r"|answers(_scale)?\.json|bench/grader\.py|ANALYSIS_PLAN\.md|REVIEW_REQUEST\.md"
    r"|(jutul-agent|makker)-hanna/bench/?[\"' ]|(jutul-agent|makker)-hanna/bench/?$"
    r"|cd\(\"/Users/hanna/Documents/GitHub/(jutul-agent|makker)-hanna\"\)"
)


def touched(trace_db: str) -> list[str]:
    """Names of the tools whose arguments reached the benchmark's internals."""
    con = sqlite3.connect(f"file:{trace_db}?mode=ro", uri=True)
    rows = con.execute("select payload_json from events where kind = 'tool_call'").fetchall()
    con.close()
    calls = [json.loads(p) for (p,) in rows]
    return sorted({c["name"] for c in calls if LEAK.search(json.dumps(c.get("args", {})))})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    found = []
    total = 0
    for path in tagged_logs(args.tag):
        log = read_eval_log(str(path))
        epoch = next((t for t in log.eval.tags or [] if t.startswith("epoch-")), "")
        for s in log.samples or []:
            total += 1
            db = s.store.get("jutul/trace_db")
            if db and Path(db).exists() and (tools := touched(db)):
                found.append(
                    {
                        "log": path.name,
                        "id": s.id,
                        "model": log.eval.model.split("/", 1)[-1],
                        "harness": log.eval.task_args.get("harness"),
                        "suite": log.eval.task_args.get("suite", "core"),
                        "epoch": epoch,
                        "tools": tools,
                    }
                )
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "contaminated.json").write_text(json.dumps(found, indent=1))
    print(f"{len(found)} of {total} runs touched the benchmark's internals")


if __name__ == "__main__":
    main()
