"""Common matplotlib style and axis labels for the plots of the toys.

Usage::

    from kspipi import plotstyle
    plotstyle.use()
    fig, ax = plt.subplots()
    ...
    ax.set_xlabel(plotstyle.LABELS["m2_kspip"])
    plotstyle.tag(ax)            # "D0 -> KS pi+ pi- toys" in the corner
    plotstyle.save(fig, outdir / "name")   # png (dpi 150) + pdf

Plain matplotlib only (no mplhep), so it works in the uv environment as is.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

LABELS = {
    # Dalitz variables: m+^2 = m^2(KS pi+) = s_bc, m-^2 = m^2(KS pi-) = s_ab
    "m2_kspip": r"$m^2_+ \equiv m^2(K^0_S\pi^+)$ [GeV$^2/c^4$]",
    "m2_kspim": r"$m^2_- \equiv m^2(K^0_S\pi^-)$ [GeV$^2/c^4$]",
    "m2_pipi": r"$m^2(\pi^+\pi^-)$ [GeV$^2/c^4$]",
    "t": r"$t/\tau_{D^0}$",
    "x": r"$x$",
    "y": r"$y$",
    "pull_x": r"pull$(x)$",
    "pull_y": r"pull$(y)$",
    "candidates": "Candidates",
    "toys": "Toys",
}

DEFAULT_TAG = r"$D^0\to K^0_S\pi^+\pi^-$ toys"

_RC = {
    "font.family": "serif",
    "font.size": 13,
    "axes.labelsize": 14,
    "axes.titlesize": 13,
    "legend.fontsize": 11,
    "legend.frameon": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.minor.size": 3,
    "ytick.minor.size": 3,
    "axes.linewidth": 1.0,
    "lines.linewidth": 1.5,
    "errorbar.capsize": 0,
    "image.cmap": "viridis",
    "figure.dpi": 100,
    "savefig.bbox": "tight",
    "mathtext.fontset": "cm",
}


def use() -> None:
    """Apply the project style to all following figures."""
    mpl.rcParams.update(_RC)


def tag(ax, text: str = DEFAULT_TAG, loc: str = "upper left") -> None:
    """Write the sample tag inside the axes (default: upper left corner)."""
    x, ha = (0.04, "left") if "left" in loc else (0.96, "right")
    y, va = (0.95, "top") if "upper" in loc else (0.05, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=12)


def save(fig, stem: str | Path, formats: tuple[str, ...] = ("png", "pdf"), dpi: int = 150) -> list[Path]:
    """Save ``fig`` as ``stem.<fmt>`` for each format; returns the written paths."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = stem.with_suffix(f".{fmt}")
        fig.savefig(path, dpi=dpi)
        paths.append(path)
    return paths
