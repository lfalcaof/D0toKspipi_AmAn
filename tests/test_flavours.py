"""Joint D0 + D0bar likelihood and helpers of the maps."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from kspipi import effects
from kspipi.models import AmplitudeModel
from kspipi.phasespace import DomainSampler
from kspipi.rate import rate_numpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Fitter"))
MASSES = (0.13957039, 0.497611, 0.13957039, 1.86484)


@pytest.fixture(scope="module")
def points():
    rng = np.random.default_rng(3)
    s_m, s_p, t = DomainSampler(MASSES, 0.5, 8.0)(20_000, rng)
    return s_m, s_p, t


def test_linear_interpolation_exact_on_linear_function():
    c = [np.linspace(0, 1, 11), np.linspace(-1, 2, 7)]
    values = 2 * c[0][:, None] - 3 * c[1][None, :] + 0.5
    x, y = np.random.default_rng(1).uniform(0, 1, 100), np.random.default_rng(2).uniform(-1, 2, 100)
    assert np.allclose(effects.multilinear(values, c, [x, y]), 2 * x - 3 * y + 0.5)


def test_pipi_variables_cos_is_odd_under_swap(points):
    s_m, s_p, _ = points
    q1, c1 = effects.pipi_variables(s_m, s_p)
    q2, c2 = effects.pipi_variables(s_p, s_m)
    assert np.allclose(q1, q2)
    assert np.allclose(c1, -c2)
    assert np.all(np.abs(c1) <= 1)


def test_fit_parts_single_part_matches_make_nll(points):
    """fit_parts with one unweighted part is the likelihood of make_nll."""
    import jax.numpy as jnp

    import mixing_fit

    s_m, s_p, t = points
    a, a_bar = AmplitudeModel("belle2018").amplitudes(s_m, s_p)
    data = tuple(jnp.asarray(v) for v in (a[:5000], a_bar[:5000], t[:5000]))
    norm = tuple(jnp.asarray(v) for v in (a[5000:], a_bar[5000:], t[5000:]))
    settings = mixing_fit.MixingSettings(["x_mix", "y_mix"], {"x_mix": 0.0, "y_mix": 0.0, "qp_abs": 1.0,
                                                              "qp_phi": 0.0},
                                         {"x_mix": (-0.2, 0.2), "y_mix": (-0.05, 0.05), "qp_abs": (0.2, 2),
                                          "qp_phi": (-0.5, 0.5)})
    one = mixing_fit.fit(data, norm, "D0", settings)
    joint = mixing_fit.fit_parts([{"tag": "D0", "data": data, "norm": norm}], settings)
    for p in ("x_mix", "y_mix"):
        assert joint["values"][p] == pytest.approx(one["values"][p], abs=1e-9)
    assert joint["nll"] == pytest.approx(one["nll"], rel=1e-10)


def test_d0bar_swapped_equals_d0_at_qp_one(points):
    """A D0bar event at s^CP has the D0 rate at s for q/p = 1: the swap used for the stored frame."""
    s_m, s_p, t = points
    a, a_bar = AmplitudeModel("belle2018").amplitudes(s_m, s_p)
    r_d0 = rate_numpy(a, a_bar, t, 0.004, 0.005, tag="D0")
    r_d0bar = rate_numpy(a_bar, a, t, 0.004, 0.005, tag="D0bar")  # amplitudes at the swapped point
    assert np.allclose(r_d0, r_d0bar, rtol=1e-12)
