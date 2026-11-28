"""Run the report's tasks on Makker against an NTNU-hosted model through Inspect.

    uv run --no-sync python research/makker_eval.py --task sim_qa \
        --model Qwen/Qwen3.8-27B-FP8 --suite marathon --order 1 --harness H1-map \
        --context-window 65536 --tag window-v1
    uv run --no-sync python research/makker_eval.py --task sensitivity \
        --model moonshotai/Kimi-K2.6 --ids t1_reference --tag sensitivity-v1

Uses the NTNU key saved by the report's checkout (research/idun_connection.py
setup there), scoped to this process (NTNU_API_KEY). Needs the NTNU VPN or
campus network.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KEY_FILE = REPO.parent / "jutul-agent-hanna" / ".jutul-agent" / "idun" / "api-key"
TASKS = REPO / "src" / "makker" / "eval" / "tasks"
LOG_DIR = REPO / ".makker" / "idun" / "eval-logs"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", default="sim_qa", choices=["sim_qa", "sensitivity"])
    parser.add_argument("--model", required=True, help="Exact NTNU model id")
    parser.add_argument("--harness", default="H1", help="sim_qa: H1 or H1-map")
    parser.add_argument(
        "--suite", default="core", help="sim_qa: core, scale, session, marathon, construct"
    )
    parser.add_argument("--order", type=int, help="sim_qa marathon: run only this dataset order")
    parser.add_argument(
        "--context-window", type=int, help="Run as if the model had this many tokens"
    )
    parser.add_argument("--ids", help="Comma-separated sample ids")
    parser.add_argument("--epochs", type=int, default=1, help="Repeats per sample")
    parser.add_argument("--tag", action="append", default=[], help="Label the run (repeatable)")
    args = parser.parse_args()
    if not KEY_FILE.is_file():
        print(f"No NTNU key at {KEY_FILE}.", file=sys.stderr)
        return 1
    os.environ["NTNU_API_KEY"] = KEY_FILE.read_text().strip()

    from inspect_ai import eval as inspect_eval

    from makker.eval import ntnu_provider  # noqa: F401  (registers ntnu/...)

    task_args: dict = {}
    if args.task == "sim_qa":
        task_args = {"harness": args.harness, "suite": args.suite}
        if args.order:
            task_args["order"] = args.order
    if args.context_window:
        task_args["context_window"] = args.context_window
    if args.ids:
        task_args["ids"] = args.ids
    logs = inspect_eval(
        f"{TASKS / (args.task + '.py')}@{args.task}",
        model=f"ntnu/{args.model}",
        task_args=task_args,
        epochs=args.epochs,
        tags=args.tag,
        # One sample at a time: the solver runs one session at a time anyway.
        max_samples=1,
        fail_on_error=False,
        # Earlier reasoning is not replayed into the conversation (it derails some
        # models); a request NTNU leaves unanswered is given up on and retried.
        reasoning_history="none",
        attempt_timeout=300,
        max_retries=4,
        log_dir=str(LOG_DIR),
        display="plain",
    )
    return 0 if all(log.results is not None for log in logs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
