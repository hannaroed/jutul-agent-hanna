"""Token use of the per-question sub-agent conditions, split by agent.

    uv run --no-sync python research/subagents.py --tag extension-v1

In ``H1-sub`` and ``H1-map-sub`` one trace holds two kinds of model call: the
orchestrator's and the analysts'. An orchestrator call is followed either by a
``task`` call or by the next question (or the end of the session); every other
call belongs to an analyst. Writes results/<tag>/subagents.json with, per
model and condition, the orchestrator's share of the input tokens and the
largest prompt each kind of agent saw.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import OUT, tagged_logs
from inspect_ai.log import read_eval_log


def split(db: str) -> tuple[list[int], list[int], list[int], list[int]]:
    """Input and cached tokens of orchestrator and analyst calls in one trace."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    events = [
        (k, json.loads(p))
        for k, p in con.execute("select kind, payload_json from events order by id")
    ]
    con.close()
    orch, ana, orch_cached, ana_cached = [], [], [], []
    for i, (kind, data) in enumerate(events):
        if kind != "model_usage":
            continue
        nxt = next(
            (e for e in events[i + 1 :] if e[0] in ("tool_call", "message_user", "model_usage")),
            None,
        )
        is_orch = (
            nxt is None
            or nxt[0] == "message_user"
            or (nxt[0] == "tool_call" and nxt[1].get("name") == "task")
        )
        tokens = data.get("input_tokens") or 0
        cached = (data.get("input_token_details") or {}).get("cache_read") or 0
        (orch if is_orch else ana).append(tokens)
        (orch_cached if is_orch else ana_cached).append(cached)
    return orch, ana, orch_cached, ana_cached


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="extension-v1")
    args = parser.parse_args()
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for path in tagged_logs(args.tag):
        log = read_eval_log(str(path))
        harness = log.eval.task_args.get("harness")
        if log.eval.task_args.get("suite") != "marathon" or not harness.endswith("-sub"):
            continue
        for sample in log.samples or []:
            db = sample.store.get("jutul/trace_db")
            if not db or not Path(db).exists():
                continue
            orch, ana, oc, ac = split(db)
            if not orch:
                continue
            groups[(log.eval.model.split("/")[-1], harness)].append(
                {
                    "orchestrator_input": sum(orch),
                    "analyst_input": sum(ana),
                    "orchestrator_cached": sum(oc),
                    "analyst_cached": sum(ac),
                    "orchestrator_peak": max(orch),
                    "analyst_peak": max(ana) if ana else 0,
                    "analyst_median_prompt": statistics.median(ana) if ana else 0,
                    "analyst_calls": len(ana),
                }
            )
    out = {}
    for (model, harness), runs in sorted(groups.items()):
        total = sum(r["orchestrator_input"] + r["analyst_input"] for r in runs)
        cached = sum(r["orchestrator_cached"] + r["analyst_cached"] for r in runs)
        out[f"{model} | {harness}"] = {
            "sessions": len(runs),
            "orchestrator_share": round(sum(r["orchestrator_input"] for r in runs) / total, 3),
            "cached_share": round(cached / total, 3),
            "orchestrator_peak_median": statistics.median(r["orchestrator_peak"] for r in runs),
            "analyst_peak_median": statistics.median(r["analyst_peak"] for r in runs),
            "analyst_prompt_median": statistics.median(r["analyst_median_prompt"] for r in runs),
            "input_per_question": round(total / (40 * len(runs))),
        }
        print(f"{model} | {harness}: {out[f'{model} | {harness}']}")
    folder = OUT / args.tag
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "subagents.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
