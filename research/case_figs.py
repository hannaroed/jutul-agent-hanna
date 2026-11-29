"""Figures of the simulation cases for the Background chapter.

    julia --project=bench research/case_figs_export.jl CASES_JSON
    uv run --no-sync --with matplotlib python research/case_figs.py CASES_JSON OUT_DIR

Writes cases.pdf (the CO2 cross-section, the Egg model and the Norne field, with
permeability and wells) and saturation.pdf (saturation before and after, CO2
storage and the Egg waterflood) to OUT_DIR.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

DARCY = 9.869233e-13
INK = "#52514e"
INJ, PROD = "#1d1d1b", "#eb6834"


def _co2_grid(co2: dict, values: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i, _j, k = (np.asarray(a) for a in co2["ijk"])
    xz = np.asarray(co2["xz"])
    nx, nz = i.max(), k.max()
    X, Z, V = (np.full((nz, nx), np.nan) for _ in range(3))
    X[k - 1, i - 1], Z[k - 1, i - 1], V[k - 1, i - 1] = xz[:, 0], xz[:, 1], values
    return X, Z, V


def _egg_layer(egg: dict, values: list[float], layer: int = 1) -> np.ndarray:
    i, j, k = (np.asarray(a) for a in egg["ijk"])
    grid = np.full((j.max(), i.max()), np.nan)
    sel = k == layer
    grid[j[sel] - 1, i[sel] - 1] = np.asarray(values)[sel]
    return grid


def _egg_wells(ax, wells: list[dict]) -> None:
    for w in wells:
        injector = w["name"].startswith("INJ")
        ax.scatter(
            w["i"] - 1,
            w["j"] - 1,
            marker="v" if injector else "o",
            s=36,
            color=INJ if injector else PROD,
            edgecolor="white",
            lw=0.8,
            zorder=3,
        )


def _tidy(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def cases(d: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), width_ratios=[1.6, 1, 1])
    norm = LogNorm(vmin=1e-3, vmax=10)
    cmap = "YlOrBr"

    # CO2 storage: a sloped 2D cross-section with three layers.
    co2 = d["co2"]
    X, Z, P = _co2_grid(co2, np.asarray(co2["perm"]) / DARCY)
    ax = axes[0]
    im = ax.pcolormesh(X, Z, P, shading="nearest", cmap=cmap, norm=norm, rasterized=True)
    xz = np.asarray(co2["xz"])
    inj = np.asarray(co2["injector"]) - 1
    ax.plot(xz[inj, 0], xz[inj, 1], color=INJ, lw=2.5)
    ax.annotate(
        "injector",
        (xz[inj[-1], 0], xz[inj[-1], 1]),
        xytext=(8, 2),
        textcoords="offset points",
        fontsize=8,
        color=INJ,
    )
    ax.invert_yaxis()
    ax.set_xlabel("x (m)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("CO$_2$ storage: 5,000 cells", fontsize=9, color=INK, loc="left")
    _tidy(ax)

    # Egg: the top layer of a channelised 60 x 60 x 7 grid, 8 injectors, 4 producers.
    egg = d["egg"]
    ax = axes[1]
    ax.imshow(
        _egg_layer(egg, np.asarray(egg["perm"]) / DARCY),
        origin="upper",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        rasterized=True,
    )
    _egg_wells(ax, d["egg_wells"])
    ax.set_title("Egg waterflood: 18,553 cells", fontsize=9, color=INK, loc="left")
    ax.set_xticks([]), ax.set_yticks([])

    # Norne: a real field, seen from above; every cell centre coloured by permeability.
    norne = d["norne"]
    ax = axes[2]
    xy = np.asarray(norne["xy"])
    order = np.argsort(-np.asarray(norne["z"]))  # shallowest cells drawn last
    perm = np.clip(np.asarray(norne["perm"]) / DARCY, 1e-3, 10)
    ax.scatter(
        xy[order, 0],
        xy[order, 1],
        c=perm[order],
        s=1.6,
        cmap=cmap,
        norm=norm,
        rasterized=True,
        linewidths=0,
    )
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"Norne field: {norne['cells']:,} cells", fontsize=9, color=INK, loc="left")
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)

    cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cbar.set_label("Permeability (darcy)")
    handles = [
        plt.Line2D([], [], marker="v", ls="", color=INJ, label="injector"),
        plt.Line2D([], [], marker="o", ls="", color=PROD, label="producer"),
    ]
    axes[1].legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        fontsize=8,
        frameon=False,
    )
    fig.savefig(out / "cases.pdf", bbox_inches="tight")
    plt.close(fig)


def saturation(d: dict, out: Path) -> None:
    fig, axes = plt.subplots(
        2, 2, figsize=(9.5, 5.6), width_ratios=[1.6, 1], gridspec_kw={"hspace": 0.25}
    )
    co2, egg = d["co2"], d["egg"]

    for ax, key, when in (
        (axes[0, 0], "sg_inj", co2["t_inj"]),
        (axes[1, 0], "sg_end", co2["t_end"]),
    ):
        X, Z, S = _co2_grid(co2, co2[key])
        im = ax.pcolormesh(
            X, Z, S, shading="nearest", cmap="Blues", vmin=0, vmax=0.8, rasterized=True
        )
        ax.invert_yaxis()
        ax.set_ylabel("Depth (m)")
        ax.set_title(f"CO$_2$ saturation after {when:.0f} years", fontsize=9, color=INK, loc="left")
        _tidy(ax)
    axes[1, 0].set_xlabel("x (m)")
    axes[0, 0].tick_params(labelbottom=False)
    fig.colorbar(im, ax=axes[:, 0], shrink=0.8, pad=0.02, label="CO$_2$ (gas) saturation")

    years = egg["t_end_days"] / 365
    for ax, key, title in (
        (axes[0, 1], "sw0", "Water saturation at the start"),
        (axes[1, 1], "sw_end", f"Water saturation after {years:.0f} years"),
    ):
        im = ax.imshow(
            _egg_layer(egg, egg[key]),
            origin="upper",
            cmap="Blues",
            vmin=0,
            vmax=1,
            interpolation="nearest",
            rasterized=True,
        )
        _egg_wells(ax, d["egg_wells"])
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(im, ax=axes[:, 1], shrink=0.8, pad=0.02, label="Water saturation (Egg, top layer)")
    fig.savefig(out / "saturation.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    target = Path(sys.argv[2])
    cases(data, target)
    saturation(data, target)
    assert math.isfinite(data["co2"]["t_inj"])
