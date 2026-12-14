"""Figures for the Background chapter that are drawn from published data.

    uv run --no-sync --with matplotlib python research/background_figs.py METR_JSON OUT_DIR

METR_JSON is the data behind the headline figure of METR's Q4 2026 capability
update (https://metr.org/blog/2026-11-20-q4-2026-capability-update/, Figure
"50% time horizon by model release date"), downloaded from
https://metr.org/assets/images/q4-2026-capability-update/cad6b5d98261f80c.json.
Writes time_horizon.pdf and models.pdf to OUT_DIR. models.pdf takes its
right panel from the Artificial Analysis model pages (see PROGRESS).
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
LABELLED = {"GPT-5", "GPT-5.5", "Claude Opus 5", "GPT-6 Astra"}
# Top of the linear axis in hours; the widest intervals of the newest models run past it.
TOP = 100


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
        # A linear axis: intervals that run past the top are cut there and marked.
        ax.plot([x, x], [lo, min(hi, TOP)], color=GRID, lw=2, zorder=1)
        if hi > TOP:
            ax.scatter([x], [TOP], marker="^", s=18, color=GRID, zorder=1, clip_on=False)
        ax.scatter([x], [y], s=28, color=BLUE, edgecolor="white", lw=1, zorder=3)
        if m["model"] in LABELLED:
            ax.annotate(
                m["model"],
                (x, y),
                xytext=(-6, 6),
                textcoords="offset points",
                ha="right",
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
    ax.text(
        0.03,
        0.9,
        f"dashed line: fitted trend, doubling every {trend['doubling_months']:.1f} months",
        transform=ax.transAxes,
        fontsize=8,
        color=INK,
    )

    ax.set_ylim(0, TOP)
    ax.set_yticks(range(0, TOP + 1, 20), [f"{h} h" for h in range(0, TOP + 1, 20)])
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
    ("gpt-oss-120b", "openai/gpt-oss-120b", "2025-08-05", 117, 5.1),
    # OpenAI's closed frontier models: sizes are not published, so they appear
    # only in the right panel.
    ("GPT-6 Luna", "gpt-6-luna", "2026-09-01", None, None),
    ("GPT-6.2 Sol", "gpt-6.2-sol", "2026-11-01", None, None),
]
# Artificial Analysis Progress Index v1, from the model pages (accessed 6 Dec
# 2026). Qwen3.8-27B: low, medium and xhigh reasoning; gpt-oss-120b: low and
# high; Kimi-K2.6 with reasoning. FRONTIER is the highest score listed.
PROGRESS = {
    "Qwen3.8-27B, no reasoning": [256],
    "Qwen3.8-27B": [280, 286, 298],
    "Mistral-Medium-3.5": [255],
    "Kimi-K2.6": [284],
    "gpt-oss-120b": [215, 240],
    # The default (medium) reasoning effort, which the runs used.
    "GPT-6 Luna": [299],
    "GPT-6.2 Sol": [349],
}
FRONTIER = 368


def models(out: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.6), width_ratios=[1, 1.25])

    # Left: size against release date. Qwen's two modes are one set of weights.
    seen = set()
    for label, _, released, total, active in MODELS:
        name = label.split(",")[0]
        if total is None or name in seen:
            continue
        seen.add(name)
        x = date.fromisoformat(released)
        left.scatter([x], [total], s=55, color=BLUE, edgecolor="white", lw=1, zorder=3)
        if active != total:
            left.plot([x, x], [active, total], color=GRID, lw=2, zorder=1)
            left.scatter([x], [active], s=55, facecolor="white", edgecolor=BLUE, lw=1.5, zorder=3)
            left.annotate(
                f"{active:g}B active",
                (x, active),
                xytext=(0, -13),
                ha="center",
                textcoords="offset points",
                fontsize=8,
                color=INK,
            )
        left.annotate(
            name, (x, total), xytext=(8, -3), textcoords="offset points", fontsize=8, color=INK
        )
    left.set_yscale("log")
    left.set_yticks([3, 10, 30, 100, 300, 1000], ["3B", "10B", "30B", "100B", "300B", "1T"])
    left.minorticks_off()
    left.set_ylim(1.8, 2000)
    left.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    left.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    left.set_xlim(date(2025, 4, 15), date(2026, 12, 15))
    left.set_ylabel("Parameters")
    left.set_xlabel("Release date")

    # Right: Artificial Analysis Progress Index v1, an item-response-theory
    # estimate of general capability across all of their evaluations, which,
    # unlike the Intelligence Index, still scores the superseded Kimi-K2.6.
    # Where several reasoning settings are listed, the line spans them.
    for y, (label, *_rest) in enumerate(reversed(MODELS)):
        values = PROGRESS[label]
        if len(values) > 1:
            right.plot([min(values), max(values)], [y, y], color=GRID, lw=3, zorder=1)
        right.scatter(
            values, [y] * len(values), s=55, color=BLUE, edgecolor="white", lw=1, zorder=3
        )
    right.axvline(FRONTIER, color=INK, lw=0.8, ls=":")
    right.annotate(
        "best frontier model",
        (FRONTIER, len(MODELS) - 0.6),
        xytext=(-4, 0),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=INK,
    )
    right.set_yticks(range(len(MODELS)), [m[0] for m in reversed(MODELS)])
    right.set_ylim(-0.5, len(MODELS) - 0.3)
    right.set_xlim(200, 380)
    right.set_xlabel("Artificial Analysis Progress Index")

    for ax in (left, right):
        ax.grid(axis="y" if ax is left else "x", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "models.pdf")
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] != "-":
        time_horizon(Path(sys.argv[1]), Path(sys.argv[2]))
    models(Path(sys.argv[2]))
