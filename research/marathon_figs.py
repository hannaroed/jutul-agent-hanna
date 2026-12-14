"""Thesis figures for the marathon sessions (reads marathon.json / marathon_turns.csv).

    uv run --no-sync --with matplotlib python research/marathon_figs.py \
        --tag reactive-v1 --out <dir>

Writes marathon_conditions.pdf (accuracy per condition, reactive versus
preventive, with the asked-alone accuracy) and marathon_position.pdf (accuracy
by position in the session) for the two Qwen variants.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"
MODELS = [
    ("Qwen3.8-27B-FP8", "Qwen3.8-27B"),
    ("Qwen3.8-27B-FP8-instant", "Qwen3.8-27B, no reasoning"),
]
# (condition, label, family): baseline, reactive or preventive.
ROWS = [
    ("H0", "H0 minimal", "none"),
    ("H1", "H1 default", "base"),
    ("H1-mask", "+ masking", "reactive"),
    ("H1-summ", "+ summarisation", "reactive"),
    ("H1-mask-summ", "+ masking + summ.", "reactive"),
    ("H1-map", "+ data map", "preventive"),
    ("H1-map-mask", "+ data map + masking", "mixed"),
    ("H2", "H2 budgeted", "preventive"),
]
COLOR = {
    "none": "#9a9a9a",
    "base": "#4a4a4a",
    "reactive": "#7b5cd6",
    "preventive": "#e08a1e",
    "mixed": "#b58fd0",
}
POSITION_LINES = [
    ("H0", "H0 minimal", "#9a9a9a"),
    ("H1", "H1 default", "#4a4a4a"),
    ("H1-mask", "H1 + masking", "#7b5cd6"),
    ("H1-map", "H1 + data map", "#e08a1e"),
]


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)


def conditions(summary: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, (model, title) in zip(axes, MODELS, strict=False):
        for i, (cond, _, family) in enumerate(ROWS):
            s = summary.get(f"{model} | {cond}")
            if not s:
                continue
            y = len(ROWS) - 1 - i
            lo, hi = s["ci95"]
            ax.barh(y, s["accuracy"], height=0.62, color=COLOR[family])
            ax.plot([lo, hi], [y, y], color="black", lw=0.8)
            if s["alone"] is not None:
                ax.plot([s["alone"]] * 2, [y - 0.36, y + 0.36], color="black", lw=1.6)
        ax.set_xlim(0, 1)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("Accuracy in a 40-question session", fontsize=8)
        ax.grid(axis="x", color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
        style(ax)
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels([label for _, label, _ in reversed(ROWS)], fontsize=8)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLOR[f]) for f in ("base", "reactive", "preventive")
    ]
    handles.append(plt.Line2D([0], [0], color="black", lw=1.6))
    fig.legend(
        handles,
        ["Default harness", "Reactive", "Preventive", "Asked alone"],
        loc="lower center",
        ncol=4,
        fontsize=8,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "marathon_conditions.pdf")
    plt.close(fig)


def position(rows: list[dict], out: Path, bin_size: int = 8) -> None:
    acc = defaultdict(lambda: [0, 0])
    for r in rows:
        b = (int(r["position"]) - 1) // bin_size
        a = acc[(r["model"], r["harness"], b)]
        a[0] += r["correct"] == "True"
        a[1] += 1
    bins = range(40 // bin_size)
    centres = [b * bin_size + (bin_size + 1) / 2 for b in bins]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, (model, title) in zip(axes, MODELS, strict=False):
        for cond, label, color in POSITION_LINES:
            ys = [
                acc[(model, cond, b)][0] / acc[(model, cond, b)][1]
                if acc[(model, cond, b)][1]
                else None
                for b in bins
            ]
            ax.plot(centres, ys, marker="o", ms=4, lw=1.6, color=color, label=label)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(centres)
        ax.set_xticklabels([f"{b * bin_size + 1}-{(b + 1) * bin_size}" for b in bins])
        ax.set_xlabel("Question number in the session", fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(axis="y", color="#dddddd", lw=0.6)
        style(ax)
    axes[0].set_ylabel("Accuracy", fontsize=8)
    axes[1].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "marathon_position.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    folder = RESULTS / args.tag
    summary = json.loads((folder / "marathon.json").read_text())
    rows = list(csv.DictReader((folder / "marathon_turns.csv").read_text().splitlines()))
    conditions(summary, args.out)
    position(rows, args.out)


if __name__ == "__main__":
    main()
