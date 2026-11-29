"""Run one of the report's tasks on Makker against an NTNU-hosted model through Inspect.

    uv run --no-sync python research/ntnu_eval.py --model Qwen/Qwen3.8-27B-FP8 \
        --harness H2 --ids egg-prod2-final-water-cut
    uv run --no-sync python research/ntnu_eval.py --model Qwen/Qwen3.8-27B-FP8 \
        --suite marathon --order 1 --harness H1-map --context-window 65536 --tag window-v1
    uv run --no-sync python research/ntnu_eval.py --task sensitivity \
        --model moonshotai/Kimi-K2.6 --ids t1_reference --tag sensitivity-v1

Uses the key `research/idun_connection.py setup` saved (.makker/idun/api-key),
scoped to this process (NTNU_API_KEY), so personal OPENAI_* settings are left
alone. The ntnu provider (src/makker/eval/ntnu_provider.py) is registered here,
before Inspect resolves the model. Needs the NTNU VPN or campus network.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KEY_FILE = REPO / ".makker" / "idun" / "api-key"
TASKS = REPO / "src" / "makker" / "eval" / "tasks"
LOG_DIR = Path(os.environ.get("REPORT_LOG_DIR") or REPO / ".makker" / "idun" / "eval-logs")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", default="sim_qa", choices=["sim_qa", "sensitivity"])
    parser.add_argument(
        "--model", required=True, help="Exact NTNU model id, e.g. Qwen/Qwen3.8-27B-FP8"
    )
    parser.add_argument("--harness", default="H1", help="sim_qa: a condition, e.g. H0, H1, H2")
    parser.add_argument("--dataset", help="sim_qa: only this dataset's questions")
    parser.add_argument("--tier", choices=["easy", "medium", "hard"])
    parser.add_argument("--ids", help="Comma-separated sample ids")
    parser.add_argument("--epochs", type=int, default=1, help="Repeats per sample")
    parser.add_argument(
        "--suite", default="core", choices=["core", "scale", "session", "marathon", "construct"]
    )
    parser.add_argument("--order", type=int, help="Marathon: run only this dataset order")
    parser.add_argument("--typos", action="store_true", help="Core questions with typing slips")
    parser.add_argument(
        "--context-window", type=int, help="Run as if the model had this many tokens"
    )
    parser.add_argument("--tag", action="append", default=[], help="Label the run (repeatable)")
    args = parser.parse_args()
    if not KEY_FILE.is_file():
        print("No NTNU key yet: run research/idun_connection.py setup.", file=sys.stderr)
        return 1
    os.environ["NTNU_API_KEY"] = KEY_FILE.read_text().strip()

    from inspect_ai import eval as inspect_eval

    from makker.eval import ntnu_provider  # noqa: F401  (registers ntnu/...)

    task_args: dict = {}
    if args.task == "sim_qa":
        task_args = {"harness": args.harness, "suite": args.suite}
        if args.typos:
            task_args["typos"] = True
        for name in ("dataset", "tier", "order"):
            if getattr(args, name):
                task_args[name] = getattr(args, name)
    if args.ids:
        task_args["ids"] = args.ids
    if args.context_window:
        task_args["context_window"] = args.context_window
    logs = inspect_eval(
        f"{TASKS / (args.task + '.py')}@{args.task}",
        model=f"ntnu/{args.model}",
        task_args=task_args,
        epochs=args.epochs,
        tags=args.tag,
        # One sample at a time: the solver runs one session at a time anyway, and
        # a queued sample's wait would count against its time limit.
        max_samples=1,
        # A sample that errors (e.g. its prompt outgrew the model's window) is a
        # failed sample, not a reason to stop the run.
        fail_on_error=False,
        # Do not replay earlier reasoning into the conversation; replayed inline
        # (as <think> text) it derails some models (Kimi K2.6 answered "(no content)").
        reasoning_history="none",
        # Give up on a request NTNU leaves unanswered and retry it: the sample time
        # limit does not reach a model call made through the agent bridge.
        attempt_timeout=300,
        max_retries=4,
        log_dir=str(LOG_DIR),
        display="plain",
    )
    return 0 if all(log.results is not None for log in logs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
