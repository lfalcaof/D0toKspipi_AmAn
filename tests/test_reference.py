"""Toys and fit identical to those of the code with which the framework was validated.

``data/reference_toys.npz``: 1000 events per configuration, generated before the code was
moved to this repository. ``data/reference_fit.json``: fit of a two-flavour toy with the same code.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "tests" / "data"
sys.path[:0] = [str(REPO / "Generator")]
MIXING = ["--x", "0.004", "--y", "0.0065"]
OPTIONS = REPO / "options"
CONFIGURATIONS = {
    "sbi": (1, ["--acceptance", "sbi", *MIXING]),
    "sbi_d0bar_cpv": (2, ["--acceptance", "sbi", *MIXING, "--qop", "0.9", "--qop-phase", "0.1", "--tag", "D0bar"]),
    "factorised": (3, ["--acceptance", "factorised", *MIXING]),
    "belle_cache": (4, ["--model", "belle_cache", *MIXING]),
    "norm_sbi": (5, ["--acceptance", "sbi", "--sample", "norm"]),
    "run2_LL": (6, ["--effects", f"{OPTIONS}/run2_block8_LL.yaml", "--tag", "both", *MIXING]),
    "run2_DD": (7, ["--effects", f"{OPTIONS}/run2_block8_DD.yaml", "--tag", "both", *MIXING]),
    "norm_run2_LL_simtime": (8, ["--effects", f"{OPTIONS}/run2_block8_LL_simtime.yaml", "--sample", "norm"]),
}


def _generate(seed, arguments):
    from generate import Generator, make_parser

    settings = ["--outdir", ".", "--batch", "200000", "--pilot", "200000", "--nevents", "1000"]
    return Generator(make_parser().parse_args([*settings, *arguments])).generate(seed)[0]


@pytest.mark.parametrize("name", CONFIGURATIONS)
def test_same_toys(name):
    with np.load(DATA / "reference_toys.npz") as f:
        expected = f[name]
    np.testing.assert_allclose(_generate(*CONFIGURATIONS[name]), expected, rtol=1e-9, atol=1e-12)


def test_sbi_option_file_is_the_sbi_acceptance():
    seed, _ = CONFIGURATIONS["sbi"]
    toys = _generate(seed, ["--effects", str(OPTIONS / "run3_sbi.yaml"), "--tag", "D0", *MIXING])
    with np.load(DATA / "reference_toys.npz") as f:
        np.testing.assert_allclose(toys, f["sbi"], rtol=1e-9, atol=1e-12)


def test_same_fit(tmp_path):
    """Two-flavour toy, wrong decay-time acceptance and partial asymmetry correction included."""
    reference = json.loads((DATA / "reference_fit.json").read_text())
    env = {**os.environ, "OUTPUT_ROOT": str(tmp_path), "CAMPAIGN": "c", "USE_GPU": "0", "PYTHON_BIN": sys.executable,
           "SEED_END": "1", "NFIT_MIXING": "0", "NNORM_MIXING": "0", **reference["settings"]}
    subprocess.run(["bash", "run_campaign.sh"], cwd=REPO, env={**env, "EFFECTS": "options/run2_block8_LL.yaml",
                   "NORM_EFFECTS": "options/run2_block8_LL_simtime.yaml"}, check=True, capture_output=True)
    with (tmp_path / "c/fits/ref/summary_mixing.csv").open() as f:
        row = next(csv.DictReader(f))
    for p in ("x_mix", "y_mix"):
        error = reference[f"{p}_err"]
        assert float(row[p]) == pytest.approx(reference[p], abs=1e-3 * error)
        assert float(row[f"{p}_err"]) == pytest.approx(error, rel=1e-2)
