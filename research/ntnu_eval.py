"""Run one of the report's tasks on Makker against an NTNU-hosted model through Inspect.

    uv run --no-sync python research/ntnu_eval.py --model Qwen/Qwen3.8-27B-FP8 \
        --harness H2 --ids egg-prod2-final-water-cut
    uv run --no-sync python research/ntnu_eval.py --model Qwen/Qwen3.8-27B-FP8 \
        --suite marathon --order 1 --harness H1-map --context-window 65536 --tag window-v1
    uv run --no-sync python research/ntnu_eval.py --task sensitivity \
        --model moonshotai/Kimi-K2.6 --ids t1_reference --tag sensitivity-v1

Uses the key `research/idun_connection.py setup` saved (.makker/idun/api-key),
scoped to this process (NTNU_API_KEY), so personal OPENAI_* settings are left
alone. NTNU's server is a Makker endpoint (``providers.toml``) in a Makker home of
the report's own (REPORT_HOME), which also holds the Julia env and the session
traces. Needs the NTNU VPN or campus network.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KEY_FILE = REPO / ".makker" / "idun" / "api-key"
TASKS = REPO / "src" / "makker" / "eval" / "tasks"
REPORT_HOME = Path(
    os.environ.get("REPORT_HOME") or Path.home() / ".local" / "share" / "makker-report-0.5"
)
NTNU_BASE_URL = "https://llm.hpc.ntnu.no/v1"
EXPECTED_SKILLS = REPO / "research" / "expected_skills.json"
# What the NTNU models ran with: the server refuses prompts over 262,144 tokens,
# and Makker sets its own window to two thirds of that.
NTNU_PROMPT_LIMIT = 262_144
NTNU_CONTEXT_WINDOW = 174_762
TOR_SKILL = REPO / "research" / "tor_sensitivity" / "jutuldarcy-sensitivities"
TOR_EXPECTED_SKILLS = REPO / "research" / "tor_sensitivity" / "expected_skills_with_skill.json"
TOR_TASKS = (
    "t1_reference",
    "t2_heldout",
    "t3_sign_trap",
    "t4_stale_model",
    "t5_loose_tolerance",
    "t6_interpretation",
)
LOG_DIR = Path(os.environ.get("REPORT_LOG_DIR") or REPO / ".makker" / "idun" / "eval-logs")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--task", default="sim_qa", choices=["sim_qa", "sensitivity", "tor_sensitivity"]
    )
    parser.add_argument(
        "--with-tor-skill",
        action="store_true",
        help="tor_sensitivity: load Tor's jutuldarcy-sensitivities skill (condition B)",
    )
    parser.add_argument(
        "--model", required=True, help="Exact NTNU model id, e.g. Qwen/Qwen3.8-27B-FP8"
    )
    parser.add_argument(
        "--provider",
        default="ntnu",
        choices=["ntnu", "openai"],
        help="ntnu (free, needs the VPN) or openai (frontier models, e.g. gpt-6-luna; "
        "reads OPENAI_API_KEY from this repository's .env and costs money)",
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
    # The Julia env is fixed for the whole campaign. Without this, the solver runs
    # Pkg.update on the shared eval env before the first sample (a hand-started
    # rerun on 9 Dec 2026 moved Jutul 0.5.9 -> 0.5.10 that way).
    os.environ.setdefault("MAKKER_EVAL_FROZEN_ENV", "1")
    if args.provider == "ntnu":
        if not KEY_FILE.is_file():
            print("No NTNU key yet: run research/idun_connection.py setup.", file=sys.stderr)
            return 1
        os.environ["NTNU_API_KEY"] = KEY_FILE.read_text().strip()

    # Guards against an agent changing what the runs depend on (on 5 Dec 2026 one
    # overwrote and deleted a built-in skill): every sample must load the skills
    # the campaign started with, and the file tools refuse writes in this repository.
    if args.task == "tor_sensitivity" and args.with_tor_skill:
        # Condition B: Tor's skill as a skill under test, and the skill list that
        # includes it (research/tor_sensitivity/SOURCE.txt).
        os.environ["MAKKER_EVAL_SKILLS"] = str(TOR_SKILL)
        os.environ.setdefault("MAKKER_EVAL_EXPECTED_SKILLS", str(TOR_EXPECTED_SKILLS))
    elif args.with_tor_skill:
        print("--with-tor-skill only applies to --task tor_sensitivity.", file=sys.stderr)
        return 1
    os.environ.setdefault("MAKKER_EVAL_EXPECTED_SKILLS", str(EXPECTED_SKILLS))
    os.environ.setdefault("MAKKER_READONLY_ROOTS", str(REPO))

    from inspect_ai import eval as inspect_eval

    from makker.endpoints import endpoints, save_endpoint
    from makker.eval.solver import load_eval_credentials
    from makker.paths import set_state_home

    set_state_home(REPORT_HOME)
    if "ntnu" not in endpoints():
        save_endpoint("ntnu", NTNU_BASE_URL, {})
    load_eval_credentials()
    if args.provider == "openai" and not os.environ.get("OPENAI_API_KEY"):
        print("No OPENAI_API_KEY: put it in this repository's .env.", file=sys.stderr)
        return 1
    if args.provider == "openai":
        # The NTNU models' limits: Makker's context window and the server's
        # refusal of any prompt over 262,144 tokens.
        from makker.eval.solver import PROMPT_LIMIT_ENV

        os.environ.setdefault(PROMPT_LIMIT_ENV, str(NTNU_PROMPT_LIMIT))
        args.context_window = args.context_window or NTNU_CONTEXT_WINDOW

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
    if args.task == "tor_sensitivity":
        # One Inspect task per T; --ids picks some of them.
        names = args.ids.split(",") if args.ids else list(TOR_TASKS)
        task_spec = [f"{TASKS / 'tor_sensitivity.py'}@{name}" for name in names]
        task_args = {}
    else:
        task_spec = f"{TASKS / (args.task + '.py')}@{args.task}"
    logs = inspect_eval(
        task_spec,
        model=f"openai/{args.model}"
        if args.provider == "openai"
        else f"openai-api/ntnu/{args.model}",
        task_args=task_args,
        epochs=args.epochs,
        tags=args.tag,
        # One sample at a time: the solver runs one session at a time anyway, and
        # a queued sample's wait would count against its time limit.
        max_samples=1,
        # A sample that errors (e.g. its prompt outgrew the model's window) is a
        # failed sample, not a reason to stop the run.
        fail_on_error=False,
        log_dir=str(LOG_DIR),
        display="plain",
    )
    return 0 if all(log.results is not None for log in logs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
