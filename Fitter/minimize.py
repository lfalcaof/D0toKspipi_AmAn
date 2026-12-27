"""iminuit minimisation of a jax negative log-likelihood (MIGRAD + HESSE).

Parameters are named; each has (init, low, high) and floats or is fixed at init. The
gradient is computed by jax. errordef = 0.5 (negative log-likelihood).
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np


def minimise(nll: Callable, names: list[str], init: dict[str, float],
             limits: dict[str, tuple[float | None, float | None]] | None = None,
             fixed: list[str] | None = None, use_hesse: bool = True, args: tuple = ()) -> dict:
    """``nll(p, *args)`` maps a jax array of all parameters (order of ``names``) to a scalar.

    Large arrays should be passed in ``args`` rather than captured by ``nll``: captured
    arrays are embedded in the compiled function as constants.
    """
    import jax  # ruff: ignore[import-outside-top-level]
    from iminuit import Minuit  # ruff: ignore[import-outside-top-level]

    value_and_grad = jax.jit(jax.value_and_grad(nll))
    calls = {"n": 0}

    def fcn(p):
        calls["n"] += 1
        return float(value_and_grad(np.asarray(p, dtype=float), *args)[0])

    def grad(p):
        return np.asarray(value_and_grad(np.asarray(p, dtype=float), *args)[1], dtype=float)

    start = time.time()
    m = Minuit(fcn, np.array([init[n] for n in names], dtype=float), grad=grad, name=names)
    m.errordef = Minuit.LIKELIHOOD
    for name, (lo, hi) in (limits or {}).items():
        m.limits[name] = (-np.inf if lo is None else lo, np.inf if hi is None else hi)
    for name in fixed or []:
        m.fixed[name] = True
    m.migrad()
    if use_hesse and m.valid:
        m.hesse()
    free = [n for n in names if not m.fixed[n]]
    cov = None
    if m.covariance is not None:
        cov = [[float(m.covariance[a, b]) for b in free] for a in free]
    return {
        "valid": bool(m.valid), "accurate": bool(m.accurate), "edm": float(m.fmin.edm),
        "nll": float(m.fval), "calls": calls["n"], "time_s": time.time() - start,
        "values": {n: float(m.values[n]) for n in names},
        "errors": {n: (float(m.errors[n]) if not m.fixed[n] else 0.0) for n in names},
        "free": free, "covariance": cov,
        "at_limit": bool(m.fmin.has_parameters_at_limit),
    }
