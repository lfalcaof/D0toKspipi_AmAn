"""Checks of the shared code of the generator and the fitter (src/kspipi)."""

from __future__ import annotations

import numpy as np
import pytest
from tensorwaves.function.sympy import create_function, create_parametrized_function

from aman_examples.d02kspipi import formulate_model
from aman_examples.mixing import formulate_mixing_model
from aman_examples.parametric_acceptance import formulate_acceptance
from aman_examples.phasespace import is_inside
from kspipi.acceptance import Acceptance
from kspipi.models import AmplitudeModel, parse_switches
from kspipi.phasespace import DomainSampler
from kspipi.rate import rate_bound, rate_jax, rate_numpy


@pytest.fixture(scope="module")
def model():
    return AmplitudeModel()


@pytest.fixture(scope="module")
def points(model):
    rng = np.random.default_rng(3)
    s_m, s_p, t = DomainSampler(model.masses, 0.5, 8.0)(5000, rng)
    return s_m, s_p, t


def test_basis_reproduces_aman_amplitude(model, points):
    s_m, s_p, _ = points
    reference = formulate_model()
    function = create_function(reference.amplitude.doit().xreplace(reference.parameter_defaults), "numpy")
    expected = np.asarray(function({"m2_kspim": s_m, "m2_kspip": s_p}))
    np.testing.assert_allclose(model.amplitude(s_m, s_p), expected, rtol=1e-10)
    a, a_bar = model.amplitudes(s_m, s_p)
    np.testing.assert_allclose(a_bar, np.asarray(function({"m2_kspim": s_p, "m2_kspip": s_m})), rtol=1e-10)


def test_switch_off_removes_component(points):
    s_m, s_p, _ = points
    full = AmplitudeModel()
    no_omega = AmplitudeModel(switches=parse_switches("omega=false"))
    b = full.basis(s_m, s_p)
    expected = full.coefficients() @ b - full.couplings["omega"] * b[full.active.index("omega")]
    np.testing.assert_allclose(no_omega.amplitude(s_m, s_p), expected, rtol=1e-10, atol=1e-12)


def test_belle_cache_close_to_analytic(points):
    s_m, s_p, _ = points
    cache = AmplitudeModel("belle_cache")
    analytic = AmplitudeModel()
    ratio = cache.amplitude(s_m, s_p) / analytic.amplitude(s_m, s_p)
    # binned (piecewise constant) vs continuous: same model up to bin effects
    assert np.median(np.abs(ratio - 1)) < 0.02


@pytest.mark.parametrize("tag", ["D0", "D0bar"])
def test_rate_matches_aman_mixing(points, tag):
    rng = np.random.default_rng(4)
    n = 200
    a = rng.normal(size=n) + 1j * rng.normal(size=n)
    a_bar = rng.normal(size=n) + 1j * rng.normal(size=n)
    t = points[2][:n]
    pars = {"x": 0.03, "y": -0.02, "qop": 0.9, "phase": 0.3}
    mix = formulate_mixing_model(initial_d0=(tag == "D0"))
    f = create_parametrized_function(mix.intensity.doit(), mix.parameter_defaults, "numpy")
    f.update_parameters({"x": pars["x"], "y": pars["y"], R"\left|q/p\right|": pars["qop"], R"\phi_{q/p}": pars["phase"]})
    expected = f({"A_f": a, R"\bar{A}_f": a_bar, "t": t})
    got = rate_numpy(a, a_bar, t, pars["x"], pars["y"], pars["qop"], pars["phase"], tag=tag)
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    got_jax = rate_jax(a, a_bar, t, pars["x"], pars["y"], pars["qop"], pars["phase"], tag)
    np.testing.assert_allclose(np.asarray(got_jax), expected, rtol=1e-12)
    assert np.all(rate_bound(a, a_bar, pars["x"], pars["y"], pars["qop"], t.max()) >= got)


def test_acceptance_is_v4_over_majorant(points):
    s_m, s_p, t = points
    acc = Acceptance("sbi", 0.5, 8.0)
    v4 = np.asarray(formulate_acceptance().function("numpy")({"m2_kspim": s_m, "m2_kspip": s_p, "t": t}))
    np.testing.assert_allclose(acc(s_m, s_p, t), v4 / acc.majorant, rtol=1e-12)
    assert acc.majorant == pytest.approx(1.115394184313253, rel=1e-12)
    tt = np.linspace(0.5, 7.999, 200001)
    values = acc(np.full_like(tt, 1.0), np.full_like(tt, 1.0), tt)
    assert values.max() <= 1
    assert acc(s_m[:3], s_p[:3], np.array([0.4, 8.0, 9.0])).tolist() == [0, 0, 0]


def test_domain_sampler(model):
    rng = np.random.default_rng(5)
    s_m, s_p, t = DomainSampler(model.masses, 0.5, 8.0)(200_000, rng)
    assert np.all(is_inside(s_m, s_p, *model.masses))
    assert t.min() >= 0.5 and t.max() < 8.0
    # mean of exp(-t) truncated to [0.5, 8): 1 + (a e^-a - b e^-b)/(e^-a - e^-b)
    a, b = 0.5, 8.0
    mean = 1 + (a * np.exp(-a) - b * np.exp(-b)) / (np.exp(-a) - np.exp(-b))
    assert t.mean() == pytest.approx(mean, abs=4 * t.std() / np.sqrt(len(t)))
    assert np.mean(s_m) == pytest.approx(np.mean(s_p), abs=0.01)
