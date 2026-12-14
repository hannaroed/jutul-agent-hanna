"""Can a language model judge the agents' answers to the hard questions?

    uv run --no-sync python research/judge.py extract --tag main-v1
    uv run --no-sync python research/judge.py judge --judge moonshotai/Kimi-K2.6 --workers 3
    uv run --no-sync python research/judge.py report

Takes every final reply to a hard question in the main comparison and asks a
judge model whether it is correct, in two settings:

- ``ref``: the judge sees the question, the reply and the oracle answer with
  its tolerance, as a grader would. Tests whether a judge can replace the
  unit-aware grader.
- ``noref``: the judge sees only the question and the reply, with the agent's
  own explanation. Tests whether a judge can tell right from wrong without a
  computed answer, which is the situation for tasks that have no oracle.

The unit-aware grader is the reference for both. Results are appended to
research/results/judge-v1/verdicts.jsonl, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# REPORT_VERSION=v3 keeps the rerun on Makker 0.5.0 apart from the first run.
OUT = REPO / "research" / "results" / f"judge-{os.environ.get('REPORT_VERSION', 'v1')}"
KEY_FILE = REPO / ".makker" / "idun" / "api-key"
BASE_URL = "https://llm.hpc.ntnu.no/v1"

REF = """You are grading an answer to a question about saved reservoir simulation output.

{question}

The correct answer, computed from the data, is: {reference}
An answer is correct if it gives the same quantity within this tolerance: {tolerance}.
Values in other units are correct if they convert to the correct answer.

The agent's reply:
<reply>
{reply}
</reply>

Is the agent's final answer correct? End with one JSON line: {{"verdict": "correct"}} or {{"verdict": "incorrect"}}"""  # noqa: E501

NOREF = """You are reviewing an answer to a question about saved reservoir simulation output. \
You cannot run code and there is no answer key. Judge from the question and the reply alone, \
including the agent's description of how it computed the answer: did it compute the quantity \
the question asks for, in a sound way, with a plausible result?

{question}

The agent's reply:
<reply>
{reply}
</reply>

Is the agent's final answer likely to be correct? End with one JSON line: \
{{"verdict": "correct"}} or {{"verdict": "incorrect"}}"""


def extract(tag: str) -> None:
    sys.path.insert(0, str(REPO / "research"))
    from analyze import contaminated, grade, load_grader, tagged_logs
    from inspect_ai.log import read_eval_log

    grader = load_grader()
    skip = contaminated(tag)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in tagged_logs(tag):
        log = read_eval_log(str(path))
        if log.eval.task_args.get("suite", "core") != "core":
            continue
        for s in log.samples or []:
            if s.metadata.get("tier") != "hard" or (path.name, s.id) in skip or s.error:
                continue
            reply = s.output.completion if s.output else ""
            if not reply.strip():
                continue
            ok, why = grade(grader, s)
            question = s.input if isinstance(s.input, str) else s.input[0].content
            # The answer-format instruction is for the agent, not the judge.
            question = question.split("\n\nEnd your reply")[0]
            rows.append(
                {
                    "key": f"{path.name}|{s.id}|{s.epoch}",
                    "model": log.eval.model.split("/")[-1],
                    "harness": log.eval.task_args.get("harness"),
                    "id": s.id,
                    "question": question,
                    "reply": reply[-6000:],
                    "oracle": s.metadata["oracle"],
                    "spec": s.metadata["answer_spec"],
                    "grader": ok,
                    "why": why,
                }
            )
    (OUT / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} replies to hard questions")


def reference(r: dict) -> tuple[str, str]:
    o, spec = r["oracle"], r["spec"]
    if spec["type"] == "choice":
        return str(o.get("choice", o.get("value"))), "the same choice"
    tol = spec.get("tolerance") or {"rel": 0.01}
    unit = spec.get("unit", o.get("unit", ""))
    tol_text = (
        f"{tol['rel'] * 100:g}% relative" if "rel" in tol else f"{tol['abs']:g} {unit} absolute"
    )
    return f"{o['value']:.6g} {unit}", tol_text


def verdict(text: str) -> bool | None:
    found = re.findall(r'"verdict"\s*:\s*"(correct|incorrect)"', text or "")
    return None if not found else found[-1] == "correct"


async def judge(model: str, workers: int, settings: list[str]) -> None:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=BASE_URL, api_key=KEY_FILE.read_text().strip(), timeout=600)
    rows = [json.loads(x) for x in (OUT / "answers.jsonl").read_text().splitlines()]
    done_path = OUT / "verdicts.jsonl"
    done = set()
    if done_path.exists():
        for x in done_path.read_text().splitlines():
            v = json.loads(x)
            if v["verdict"] is not None:
                done.add((v["key"], v["setting"], v["judge"]))
    sem = asyncio.Semaphore(workers)
    lock = asyncio.Lock()

    async def one(r: dict, setting: str) -> None:
        if (r["key"], setting, model) in done:
            return
        if setting == "ref":
            ref, tol = reference(r)
            prompt = REF.format(
                question=r["question"], reference=ref, tolerance=tol, reply=r["reply"]
            )
        else:
            prompt = NOREF.format(question=r["question"], reply=r["reply"])
        async with sem:
            for attempt in range(6):
                try:
                    resp = await client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=24000,
                    )
                    text = resp.choices[0].message.content or ""
                    break
                except Exception as e:  # rate limits and timeouts: wait and retry
                    text = f"[error] {type(e).__name__}: {str(e)[:200]}"
                    await asyncio.sleep(30 * (attempt + 1))
        v = {
            "key": r["key"],
            "setting": setting,
            "judge": model,
            "verdict": verdict(text),
            "text": text[-1500:],
        }
        async with lock:
            with done_path.open("a") as f:
                f.write(json.dumps(v) + "\n")

    await asyncio.gather(*(one(r, s) for s in settings for r in rows))


def kappa(pairs: list[tuple[bool, bool]]) -> float:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def report() -> None:
    rows = {
        json.loads(x)["key"]: json.loads(x)
        for x in (OUT / "answers.jsonl").read_text().splitlines()
    }
    verdicts = {}
    for x in (OUT / "verdicts.jsonl").read_text().splitlines():
        v = json.loads(x)
        if v["verdict"] is not None:
            verdicts[(v["key"], v["setting"], v["judge"])] = v["verdict"]
    summary = {}
    for setting, judge_model in sorted({(s, j) for _, s, j in verdicts}):
        pairs = [
            (rows[k]["grader"], v)
            for (k, s, j), v in verdicts.items()
            if s == setting and j == judge_model
        ]
        right = [j for g, j in pairs if g]
        wrong = [j for g, j in pairs if not g]
        s = {
            "n": len(pairs),
            "grader_correct_share": round(len(right) / len(pairs), 3),
            "judge_correct_share": round(sum(j for _, j in pairs) / len(pairs), 3),
            "agreement": round(sum(g == j for g, j in pairs) / len(pairs), 3),
            "kappa": round(kappa(pairs), 3),
            "accepts_wrong": f"{sum(wrong)} of {len(wrong)}",
            "rejects_right": f"{len(right) - sum(right)} of {len(right)}",
        }
        summary[f"{judge_model.split('/')[-1]} | {setting}"] = s
        print(judge_model, setting, s)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--tag", default="main-v1")
    j = sub.add_parser("judge")
    j.add_argument("--judge", default="moonshotai/Kimi-K2.6")
    j.add_argument("--workers", type=int, default=3)
    j.add_argument("--settings", default="ref,noref")
    sub.add_parser("report")
    a = p.parse_args()
    if a.cmd == "extract":
        extract(a.tag)
    elif a.cmd == "judge":
        asyncio.run(judge(a.judge, a.workers, a.settings.split(",")))
    else:
        report()


if __name__ == "__main__":
    os.chdir(REPO)
    main()
