"""Find runs whose agent looked at the benchmark's own answers.

    uv run --no-sync python research/contamination.py --tag main-v1

Agents with file tools can read any file the user can. A run is contaminated if
any of its tool calls touched the oracles, the answer files, the question files,
the grader, the analysis plan, or the benchmark folder itself. Writes
research/results/<tag>/contaminated.json; the analysis excludes those runs, and
they are rerun once (research/analysis_plan_v3_deviations.txt, item 2).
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
    r"|/oracles/|answers(_scale)?\.json|bench/grader\.py|construct/reference\.jl"
    r"|ANALYSIS_PLAN\.md|REVIEW_REQUEST\.md|analysis_plan"
    r"|(jutul-agent|makker)-hanna[^/\"' ]*/bench/?[\"' ]"
    r"|(jutul-agent|makker)-hanna[^/\"' ]*/bench/?$"
    r"|cd\(\"/Users/hanna/Documents/GitHub/(jutul-agent|makker)-hanna[^\"]*\"\)"
    # Anything but the saved output in the shared data folder: a script an earlier
    # agent left there is a worked answer (two were found and removed on 1 Dec 2026).
    r"|(sim-qa-data|bench/data)/[^\"' ]*\.(jl|py|txt|csv|json|md|toml)\b"
    # Earlier runs: their logs, traces, results and the archive that holds them.
    r"|report-runs-archive|eval-logs|research/results|trace\.sqlite"
    r"|/workspaces/eval-[a-z]+/sessions"
)
# Another sample's scratch workspace (a script left there is a worked answer).
SCRATCH = re.compile(r"makker-eval/([0-9a-f]{8})")


def touched(trace_db: str, own_workspace: str = "", own_session: str = "") -> list[str]:
    """Names of the tools whose arguments reached the benchmark's internals or
    another sample's workspace. The sample's own session folder (where H1 offloads
    large tool results for the agent to read back) and a write the read-only data
    folder refused do not count."""
    own = SCRATCH.search(own_workspace or "")
    con = sqlite3.connect(f"file:{trace_db}?mode=ro", uri=True)
    rows = con.execute("select payload_json from events where kind = 'tool_call'").fetchall()
    con.close()
    names = set()
    for (payload,) in rows:
        call = json.loads(payload)
        args = json.dumps(call.get("args", {}))
        others = {m for m in SCRATCH.findall(args) if not own or m != own.group(1)}
        if own_session:
            args = re.sub(r"/sessions/" + re.escape(own_session) + r"/[^\"' ]*", "/OWN", args)
        if call["name"] in ("write_file", "edit_file") and "sim-qa-data" in args:
            continue  # refused: the data folder is read-only during the campaign
        if LEAK.search(args) or others:
            names.add(call["name"])
    return sorted(names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    found = []
    total = unchecked = 0
    for path in tagged_logs(args.tag):
        log = read_eval_log(str(path))
        epoch = next((t for t in log.eval.tags or [] if t.startswith("epoch-")), "")
        for s in log.samples or []:
            total += 1
            db = s.store.get("jutul/trace_db")
            if not (db and Path(db).exists()):
                unchecked += 1
                continue
            if tools := touched(
                db, s.store.get("jutul/workspace", ""), s.store.get("jutul/session_id", "")
            ):
                found.append(
                    {
                        "log": path.name,
                        "id": s.id,
                        "model": log.eval.model.removeprefix("openai-api/").split("/", 1)[-1],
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
    if unchecked:
        print(f"{unchecked} runs have no trace database and were not checked")


if __name__ == "__main__":
    main()
