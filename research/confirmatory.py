"""The four confirmatory tests of research/analysis_plan_v3.txt (tag reactive-v3).

    uv run --no-sync python research/confirmatory.py

The unit is a pair of long sessions with the same model and the same dataset order
(orders 1-15, Qwen3.8-27B with and without reasoning: 30 pairs). For each hypothesis
the difference between the two conditions is taken per pair and tested with a
two-sided sign-flip permutation test (100,000 random sign assignments). The effect
is the mean difference with a 95% bootstrap interval over pairs (10,000 resamples).
The four p-values are corrected with Holm's method at a family-wise level of 0.05.
The same test per model (15 pairs) is reported as secondary. Sessions that
research/contamination.py flags are left out (none are left after the reruns).
Writes research/results/reactive-v3/confirmatory.json.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import OUT, contaminated, session_turns, tagged_logs
from inspect_ai.log import read_eval_log

TAG = "reactive-v3"
MODELS = ("Qwen3.8-27B-FP8", "Qwen3.8-27B-FP8-instant")
ORDERS = range(1, 16)
HYPOTHESES = [
    ("P1", "Masking changes session accuracy", "H1-mask", "H1", "accuracy"),
    ("P2", "Summarisation changes session accuracy", "H1-summ", "H1", "accuracy"),
    ("P3", "The data map changes accuracy under masking", "H1-map-mask", "H1-mask", "accuracy"),
    ("P4", "The data map changes input tokens per question", "H1-map", "H1", "tokens"),
]
SIGN_FLIPS, BOOTSTRAPS, ALPHA = 100_000, 10_000, 0.05


def sessions() -> dict[tuple[str, str, int], dict]:
    """(model, condition, order) -> session accuracy and mean input tokens per question."""
    excluded = contaminated(TAG)
    out = {}
    for path in tagged_logs(TAG):
        log = read_eval_log(str(path))
        if log.status != "success":
            continue
        model = log.eval.model.split("/")[-1]
        args = log.eval.task_args
        for s in log.samples or []:
            if (path.name, s.id) in excluded or (path.name, s.id, s.epoch) in excluded:
                continue
            turns = session_turns(s)
            usage = s.scores["token_usage"].value
            out[(model, args["harness"], int(args["order"]))] = {
                "accuracy": sum(t["correct"] for t in turns) / len(turns),
                "tokens": usage["input"] / len(turns),
            }
    return out


def sign_flip(diffs: list[float], rng: random.Random) -> float:
    observed = abs(statistics.fmean(diffs))
    hits = sum(
        abs(statistics.fmean(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12
        for _ in range(SIGN_FLIPS)
    )
    return (hits + 1) / (SIGN_FLIPS + 1)


def bootstrap(diffs: list[float], rng: random.Random) -> tuple[float, float]:
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(BOOTSTRAPS))
    return means[int(0.025 * BOOTSTRAPS)], means[int(0.975 * BOOTSTRAPS) - 1]


def test(data: dict, a: str, b: str, outcome: str, models: tuple[str, ...]) -> dict:
    diffs, missing = [], []
    for model in models:
        for order in ORDERS:
            x, y = data.get((model, a, order)), data.get((model, b, order))
            if x is None or y is None:
                missing.append(f"{model} order {order}")
                continue
            diffs.append(x[outcome] - y[outcome])
    rng = random.Random(2026)
    low, high = bootstrap(diffs, rng)
    return {
        "pairs": len(diffs),
        "missing_pairs": missing,
        "mean_a": statistics.fmean(
            data[(m, a, o)][outcome] for m in models for o in ORDERS if (m, a, o) in data
        ),
        "mean_b": statistics.fmean(
            data[(m, b, o)][outcome] for m in models for o in ORDERS if (m, b, o) in data
        ),
        "difference": statistics.fmean(diffs),
        "ci95": [low, high],
        "a_higher_in_pairs": sum(d > 0 for d in diffs),
        "a_lower_in_pairs": sum(d < 0 for d in diffs),
        "p": sign_flip(diffs, rng),
    }


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    ranked = sorted(pvalues.items(), key=lambda kv: kv[1])
    adjusted, running = {}, 0.0
    for i, (name, p) in enumerate(ranked):
        running = max(running, min(1.0, (len(ranked) - i) * p))
        adjusted[name] = running
    return adjusted


def main() -> None:
    data = sessions()
    result = {}
    for key, label, a, b, outcome in HYPOTHESES:
        result[key] = {"hypothesis": label, "a": a, "b": b, "outcome": outcome}
        result[key]["pooled"] = test(data, a, b, outcome, MODELS)
        result[key]["per_model"] = {m: test(data, a, b, outcome, (m,)) for m in MODELS}
    adjusted = holm({k: v["pooled"]["p"] for k, v in result.items()})
    for key, value in result.items():
        value["pooled"]["p_holm"] = adjusted[key]
        value["supported"] = adjusted[key] < ALPHA
        r = value["pooled"]
        unit = "" if value["outcome"] == "accuracy" else " tokens"
        print(
            f"{key} {value['hypothesis']}: {value['a']} {r['mean_a']:.3f} vs {value['b']} "
            f"{r['mean_b']:.3f}, diff {r['difference']:+.3f}{unit} "
            f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}], {r['pairs']} pairs, "
            f"p={r['p']:.4f}, Holm p={r['p_holm']:.4f}, "
            f"{'SUPPORTED' if value['supported'] else 'not supported'}"
        )
        for model, s in value["per_model"].items():
            print(
                f"     {model}: diff {s['difference']:+.3f} [{s['ci95'][0]:+.3f}, "
                f"{s['ci95'][1]:+.3f}], p={s['p']:.4f}, {s['pairs']} pairs"
            )
    folder = OUT / TAG
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "confirmatory.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
