"""Run a queue of marathon sessions on NTNU models with a few parallel workers.

    uv run --no-sync python research/campaign.py --tag reactive-v1 --workers 3

Each job is one marathon order (all 40 core questions in one session) for one
model and condition, run as its own ``ntnu_eval.py`` process. Jobs that already
have a finished log under the tag are skipped, so the campaign can be stopped
and restarted. Starts are staggered because the first use of the shared Julia
env in a process re-resolves it.
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from pathlib import Path

from inspect_ai.log import list_eval_logs, read_eval_log

REPO = Path(__file__).resolve().parents[1]
LOG_DIR = REPO / ".jutul-agent" / "idun" / "eval-logs"

QWEN = "Qwen/Qwen3.8-27B-FP8"
ALL = ["H1", "H1-mask", "H1-summ", "H1-mask-summ", "H1-map", "H1-map-mask", "H2", "H0"]
CORE = ["H1", "H1-mask", "H1-map", "H2"]
# In priority order: the full design on the reasoning and non-reasoning Qwen,
# then the four core conditions on the two larger models.
PLAN = [
    (QWEN, ALL, 5),
    (QWEN + "-instant", ALL, 5),
    ("moonshotai/Kimi-K2.6", CORE, 3),
    ("mistralai/Mistral-Medium-3.5-128B", CORE, 3),
]
# The extension: per-question sub-agents (with and without the data map),
# recoverable masking and a masking-window check, on both Qwen variants, then
# the sub-agent conditions on the two larger models.
EXTENSION = ["H1-sub", "H1-map-sub", "H1-mask-ref", "H1-mask-keep8"]
SUB = ["H1-sub", "H1-map-sub"]
PLANS = {
    "reactive": PLAN,
    "extension": [
        (QWEN, EXTENSION, 5),
        (QWEN + "-instant", EXTENSION, 5),
        ("moonshotai/Kimi-K2.6", SUB, 3),
        ("mistralai/Mistral-Medium-3.5-128B", SUB, 3),
    ],
    # The masking baseline and H1 again, run alongside the extension, to check
    # that the extension's gains over masking are not a drift in the served model.
    "replicate": [(QWEN, ["H1-mask", "H1"], 5), (QWEN + "-instant", ["H1-mask", "H1"], 5)],
    # Orders 4 and 5 of H1 and H1 + sub-agent on the larger models, so that the
    # session-level test can reach p below 0.25 (run under the extension tag).
    "more-orders": [
        ("mistralai/Mistral-Medium-3.5-128B", ["H1", "H1-sub"], range(4, 6)),
        ("moonshotai/Kimi-K2.6", ["H1", "H1-sub"], range(4, 6)),
    ],
}


def jobs(plan: str = "reactive") -> list[tuple[str, str, int]]:
    """(model, condition, order), interleaved so every condition gets early orders.

    A plan gives either the number of orders (run from order 1) or a range of orders.
    """
    out = []
    for model, conditions, orders in PLANS[plan]:
        if isinstance(orders, int):
            orders = range(1, orders + 1)
        for order, condition in itertools.product(orders, conditions):
            out.append((model, condition, order))
    return out


def finished(tag: str) -> set[tuple[str, str, int]]:
    """Jobs with a completed log under ``tag``."""
    done = set()
    for info in list_eval_logs(str(LOG_DIR)):
        header = read_eval_log(info, header_only=True)
        if tag not in (header.eval.tags or []) or header.status != "success":
            continue
        args = header.eval.task_args
        if args.get("suite") == "marathon" and args.get("order"):
            model = header.eval.model.removeprefix("ntnu/")
            done.add((model, args["harness"], int(args["order"])))
    return done


def running_jobs(tag: str) -> set[tuple[str, str, int]]:
    """Jobs of ``tag`` with a live ntnu_eval.py process (also ones a previous launcher started)."""
    out = subprocess.run(["pgrep", "-fl", "ntnu_eval.py"], capture_output=True, text=True).stdout
    jobs_ = set()
    for line in out.splitlines():
        parts = line.split()
        if "--tag" not in parts or parts[parts.index("--tag") + 1] != tag:
            continue
        arg = {flag: parts[parts.index(flag) + 1] for flag in ("--model", "--harness", "--order")}
        jobs_.add((arg["--model"], arg["--harness"], int(arg["--order"])))
    return jobs_


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--plan", default="reactive", choices=sorted(PLANS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--stagger", type=int, default=120, help="Seconds between starts")
    parser.add_argument("--out", type=Path, required=True, help="Folder for per-job stdout")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    done = finished(args.tag)
    adopted = running_jobs(args.tag)
    queue = [job for job in jobs(args.plan) if job not in done and job not in adopted]
    print(f"{len(done)} done, {len(adopted)} already running, {len(queue)} queued", flush=True)
    running: dict[subprocess.Popen, tuple[str, str, int]] = {}
    while queue or running or adopted:
        for proc, job in list(running.items()):
            if proc.poll() is not None:
                print(f"finished {job} exit={proc.returncode}", flush=True)
                del running[proc]
        adopted &= running_jobs(args.tag)
        if queue and len(running) + len(adopted) < args.workers:
            model, condition, order = job = queue.pop(0)
            name = f"{model.split('/')[-1]}_{condition}_o{order}.log"
            cmd = [
                sys.executable,
                str(REPO / "research" / "ntnu_eval.py"),
                *("--model", model, "--harness", condition),
                *("--suite", "marathon", "--order", str(order), "--tag", args.tag),
            ]
            log = open(args.out / name, "w")  # noqa: SIM115 (closed with the process)
            running[subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)] = job
            print(f"started {job}", flush=True)
            time.sleep(args.stagger)
            continue
        time.sleep(20)
    print("campaign complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
