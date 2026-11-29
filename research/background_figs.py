"""Figures for the Background chapter that are drawn from published data.

    uv run --no-sync --with matplotlib python research/background_figs.py METR_JSON OUT_DIR

METR_JSON is the data behind the headline figure of METR's Q4 2026 capability
update (https://metr.org/blog/2026-11-20-q4-2026-capability-update/, Figure
"50% time horizon by model release date"), downloaded from
https://metr.org/assets/images/q4-2026-capability-update/cad6b5d98261f80c.json.
Writes time_horizon.pdf and models.pdf to OUT_DIR. models.pdf takes the
accuracies of the main comparison from research/results/main-v1/summary.json.
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

BLUE = "#2a78d6"
INK = "#52514e"
GRID = "#d8d7d2"
# A few points are named; the rest stay unlabelled to keep the figure readable.
LABELLED = {"GPT-4o", "o1", "GPT-5", "Claude Opus 4.6", "GPT-5.5", "GPT-6 Astra"}


def time_horizon(metr_json: Path, out: Path) -> None:
    data = json.loads(metr_json.read_text())
    tables = {t["name"]: t["rows"] for t in data["panels"][0]["tables"]}
    models = tables["models"]
    trend = tables["frontier trends"][0]

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for m in models:
        x = date.fromisoformat(m["released"])
        y = m["horizon_minutes"] / 60
        lo, hi = m["horizon_minutes_low_80"] / 60, m["horizon_minutes_high_80"] / 60
        ax.plot([x, x], [lo, hi], color=GRID, lw=2, zorder=1)
        ax.scatter([x], [y], s=28, color=BLUE, edgecolor="white", lw=1, zorder=3)
        if m["model"] in LABELLED:
            first = m["model"] == "GPT-4o"
            ax.annotate(
                m["model"],
                (x, y),
                xytext=(8, -3) if first else (-6, 6),
                textcoords="offset points",
                ha="left" if first else "right",
                fontsize=8,
                color=INK,
            )

    # The fitted frontier trend: exponential in time with the reported doubling.
    start, end = date.fromisoformat(trend["from"]), date.fromisoformat(trend["to"])
    days = (end - start).days
    xs = [start + timedelta(days=d) for d in range(0, days + 1, 7)]
    ratio = trend["horizon_minutes_to"] / trend["horizon_minutes_from"]
    ys = [trend["horizon_minutes_from"] / 60 * ratio ** ((x - start).days / days) for x in xs]
    ax.plot(xs, ys, color=BLUE, lw=1.2, ls="--", alpha=0.7, zorder=2)
    ax.annotate(
        f"doubling every {trend['doubling_months']:.1f} months",
        (xs[len(xs) // 2], ys[len(ys) // 2]),
        xytext=(10, -14),
        textcoords="offset points",
        fontsize=8,
        color=INK,
    )

    ax.set_yscale("log")
    ticks = [1 / 60, 10 / 60, 1, 8, 40]
    ax.set_yticks(ticks, ["1 min", "10 min", "1 h", "8 h", "40 h"])
    ax.set_ylim(1 / 60, 150)
    ax.minorticks_off()
    ax.set_ylabel("Task length (50% success)")
    ax.set_xlabel("Model release date")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "time_horizon.pdf")
    plt.close(fig)


# The models of this report. Release dates and sizes from the model pages on
# artificialanalysis.ai (accessed 27 Nov 2026); Kimi-K2.6 is a mixture of
# experts with 1T parameters in total, of which 32B are used for each token.
MODELS = [
    # (label, summary key, release date, total params in billions, active params)
    ("Qwen3.8-27B, no reasoning", "Qwen/Qwen3.8-27B-FP8-instant", "2026-08-14", 27, 27),
    ("Qwen3.8-27B", "Qwen/Qwen3.8-27B-FP8", "2026-08-14", 27, 27),
    ("Mistral-Medium-3.5", "mistralai/Mistral-Medium-3.5-128B", "2026-04-29", 128, 128),
    ("Kimi-K2.6", "moonshotai/Kimi-K2.6", "2026-04-20", 1000, 32),
]
HARNESS_COLORS = {"H0": "#1baf7a", "H1": "#2a78d6", "H2": "#eb6834"}
HARNESS_NAMES = {"H0": "H0 minimal", "H1": "H1 default", "H2": "H2 budgeted"}


def models(summary_json: Path, out: Path) -> None:
    summary = json.loads(summary_json.read_text())["conditions"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.2), width_ratios=[1, 1.25])

    # Left: size against release date. Qwen's two modes are one set of weights.
    seen = set()
    for label, _, released, total, active in MODELS:
        name = label.split(",")[0]
        if name in seen:
            continue
        seen.add(name)
        x = date.fromisoformat(released)
        left.scatter([x], [total], s=55, color=BLUE, edgecolor="white", lw=1, zorder=3)
        if active != total:
            left.plot([x, x], [active, total], color=GRID, lw=2, zorder=1)
            left.scatter([x], [active], s=55, facecolor="white", edgecolor=BLUE, lw=1.5, zorder=3)
            left.annotate(
                "32B active",
                (x, active),
                xytext=(8, -3),
                textcoords="offset points",
                fontsize=8,
                color=INK,
            )
        left.annotate(
            name, (x, total), xytext=(8, -3), textcoords="offset points", fontsize=8, color=INK
        )
    left.set_yscale("log")
    left.set_yticks([10, 30, 100, 300, 1000], ["10B", "30B", "100B", "300B", "1T"])
    left.minorticks_off()
    left.set_ylim(10, 2000)
    left.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    left.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    left.set_xlim(date(2026, 3, 15), date(2026, 11, 15))
    left.set_ylabel("Parameters")
    left.set_xlabel("Release date")

    # Right: accuracy on the 40 questions of the main comparison, per harness.
    for y, (_label, key, *_rest) in enumerate(reversed(MODELS)):
        values = [summary[f"{key} | {h}"]["accuracy"] for h in HARNESS_COLORS]
        right.plot([min(values), max(values)], [y, y], color=GRID, lw=3, zorder=1)
        for h, v in zip(HARNESS_COLORS, values, strict=True):
            right.scatter(
                [v],
                [y],
                s=60,
                color=HARNESS_COLORS[h],
                edgecolor="white",
                lw=1.2,
                zorder=3,
                label=HARNESS_NAMES[h] if y == 0 else None,
            )
    right.set_yticks(range(len(MODELS)), [m[0] for m in reversed(MODELS)])
    right.set_xlim(0.6, 1.0)
    right.set_xlabel("Accuracy on the 40 benchmark questions")
    right.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8, frameon=False)

    for ax in (left, right):
        ax.grid(axis="y" if ax is left else "x", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "models.pdf")
    plt.close(fig)


if __name__ == "__main__":
    time_horizon(Path(sys.argv[1]), Path(sys.argv[2]))
    models(
        Path(__file__).resolve().parent / "results" / "main-v1" / "summary.json", Path(sys.argv[2])
    )
