"""Pull study of a fit campaign (the --output-dir of run_fit.py).

For each fitted parameter with a known truth, over the valid fits: mean residual
(fit - truth) with its standard error, mean error, pull mean and width with their
uncertainties, the 68% coverage (fraction of |pull| < 1) and the failure rate.
Pull = (fit - truth) / HESSE error. Unbiased fit with correct errors: pull mean
compatible with 0, width with 1, coverage with 0.683.

Writes pulls_mixing.png / pulls_dalitz.png and pulls_*.txt in the campaign directory.

Usage:  python Fitter/analyze_campaign.py output/<campaign>/fits/<run_tag>
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np


def mean_width(values: np.ndarray) -> tuple[float, float, float, float]:
    n = len(values)
    m, s = float(np.mean(values)), float(np.std(values, ddof=1))
    return m, s / math.sqrt(n), s, s / math.sqrt(2 * (n - 1))


def analyse(path: Path, label: str) -> None:
    import matplotlib  # ruff: ignore[import-outside-top-level]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]
    from scipy import stats  # ruff: ignore[import-outside-top-level]

    rows = list(csv.DictReader(path.open()))
    valid = [r for r in rows if r["valid"] == "True"]
    params = [k[:-5] for k in rows[0] if k.endswith("_pull")]
    lines = [f"{path}: {len(valid)} valid of {len(rows)} fits "
             f"(failure rate {1 - len(valid) / len(rows):.3f})",
             f"{'parameter':28s} {'<fit-truth>':>22s} {'<error>':>10s} {'pull mean':>15s} "
             f"{'pull width':>15s} {'coverage68':>12s}"]
    ncol = min(4, len(params))
    nrow = math.ceil(len(params) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow), squeeze=False, tight_layout=True)
    for ax, p in zip(axes.flat, params, strict=False):
        pulls = np.array([float(r[f"{p}_pull"]) for r in valid if r.get(f"{p}_pull") not in ("", "nan")])
        res = np.array([float(r[p]) - float(r[f"{p}_true"]) for r in valid if r.get(f"{p}_true") not in ("", None)])
        err = np.array([float(r[f"{p}_err"]) for r in valid])
        if len(pulls) < 2:  # ruff: ignore[magic-value-comparison]
            continue
        m, dm, s, ds = mean_width(pulls)
        rm, drm, _, _ = mean_width(res)
        cov = float(np.mean(np.abs(pulls) < 1))
        dcov = math.sqrt(cov * (1 - cov) / len(pulls))
        lines.append(f"{p:28s} {rm:+10.6f} +- {drm:9.6f} {err.mean():10.6f} {m:+7.3f} +- {dm:5.3f} "
                     f"{s:7.3f} +- {ds:5.3f} {cov:6.3f} +- {dcov:4.3f}")
        ax.hist(pulls, bins=20, range=(-5, 5), color="C1")
        xs = np.linspace(-5, 5, 200)
        ax.plot(xs, len(pulls) * 0.5 * stats.norm.pdf(xs), "k--", lw=0.8)
        ax.set_title(f"{p}\nmean {m:+.2f}±{dm:.2f}, width {s:.2f}±{ds:.2f}", fontsize=9)
        ax.set_xlabel("pull")
    for ax in list(axes.flat)[len(params):]:
        ax.set_visible(False)
    text = "\n".join(lines)
    print(text)
    (path.parent / f"pulls_{label}.txt").write_text(text + "\n")
    fig.savefig(path.parent / f"pulls_{label}.png", dpi=110)
    plt.close(fig)
    print(f"-> {path.parent / f'pulls_{label}.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for label in ("mixing", "dalitz"):
        path = args.directory / f"summary_{label}.csv"
        if path.exists():
            analyse(path, label)


if __name__ == "__main__":
    main()
