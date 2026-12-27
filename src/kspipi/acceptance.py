r"""Parametric acceptances of the toys and decay-time window.

``none``  epsilon = 1 inside the window [t_min, t_max), 0 outside.
``sbi``   epsilon = v4(s+, s0, t) / M_t inside the window, 0 outside, where v4 is
          :func:`aman_examples.parametric_acceptance.formulate_acceptance` and
          M_t is a rigorous upper bound of its decay-time factor on [t_min, t_max).
          As the logistic factor is < 1, epsilon <= 1 everywhere: it can be used directly
          as an accept-reject probability with a fixed majorant (no sample-dependent max).
``factorised``  eps_DP(s) eps_t(t) built from the same v4 function
          (:mod:`kspipi.factorised`): the same Dalitz-plot and decay-time marginals
          as ``sbi`` under exp(-t), without the time-Dalitz correlation.

Acceptances read from histograms are described by an option file (:mod:`kspipi.effects`).

The overall scale of epsilon is irrelevant for the likelihood (it cancels in the
normalisation); only its shape matters.
"""

from __future__ import annotations

import numpy as np

ACCEPTANCES = ("none", "sbi", "factorised")


def time_factor_majorant(p: dict[str, float], t_min: float, t_max: float, n_edges: int = 4097) -> float:
    """Upper bound of (t - x0)^a / (b + (t - x0)^n)^m e^{-beta t} on [t_min, t_max).

    On each sub-interval [lo, hi] the numerator is bounded at hi and the denominator and
    the exponential at lo (a, n, m, beta >= 0).
    """
    x0 = p["x0"]
    lo_edge = max(t_min, x0 + 1e-12)
    edges = np.linspace(lo_edge, t_max, n_edges)
    lo, hi = edges[:-1], edges[1:]
    log_bound = p["a"] * np.log(hi - x0) - p["m"] * np.log(p["b"] + (lo - x0) ** p["n"]) - p["beta"] * lo
    return float(np.exp(np.max(log_bound)) * (1 + 1e-12))


class Acceptance:
    def __init__(self, name: str = "none", t_min: float = 0.5, t_max: float = 8.0) -> None:
        if name not in ACCEPTANCES:
            msg = f"ACCEPTANCE must be one of {ACCEPTANCES}, not {name!r}"
            raise ValueError(msg)
        self.name, self.t_min, self.t_max = name, float(t_min), float(t_max)
        self.majorant = 1.0
        if name == "sbi":
            from aman_examples.parametric_acceptance import (  # ruff: ignore[import-outside-top-level]
                V4_PARAMETERS,
                V4_TIME_RANGE,
                formulate_acceptance,
            )

            if not (V4_TIME_RANGE[0] <= self.t_min < self.t_max <= V4_TIME_RANGE[1]):
                msg = f"The v4 acceptance is defined for t in {V4_TIME_RANGE}, not [{t_min}, {t_max})"
                raise ValueError(msg)
            self._function = formulate_acceptance().function("jax")
            self.majorant = time_factor_majorant(V4_PARAMETERS, self.t_min, self.t_max)
        elif name == "factorised":
            from aman_examples.parametric_acceptance import V4_TIME_RANGE  # ruff: ignore[import-outside-top-level]

            from kspipi.factorised import FactorisedV4  # ruff: ignore[import-outside-top-level]

            if not (V4_TIME_RANGE[0] <= self.t_min < self.t_max <= V4_TIME_RANGE[1]):
                msg = f"The v4 acceptance is defined for t in {V4_TIME_RANGE}, not [{t_min}, {t_max})"
                raise ValueError(msg)
            self._factorised = FactorisedV4(self.t_min, self.t_max)

    def __call__(self, m2_kspim, m2_kspip, t) -> np.ndarray:
        """epsilon in [0, 1]."""
        t = np.asarray(t, dtype=float)
        inside = (t >= self.t_min) & (t < self.t_max)
        if self.name == "none":
            return inside.astype(float)
        if self.name == "factorised":
            value = self._factorised(m2_kspim, m2_kspip, np.where(inside, t, self.t_min))
            return np.where(inside, value, 0.0)
        from kspipi.jaxutil import evaluate  # ruff: ignore[import-outside-top-level]

        value = evaluate(self._function, {
            "m2_kspim": np.asarray(m2_kspim, dtype=float),
            "m2_kspip": np.asarray(m2_kspip, dtype=float),
            "t": np.where(inside, t, self.t_min),
        })
        return np.where(inside, value / self.majorant, 0.0)

    def describe(self) -> dict:
        info = {"acceptance": self.name, "t_window": [self.t_min, self.t_max],
                "acceptance_majorant": self.majorant}
        if self.name == "factorised":
            info["factorised"] = self._factorised.describe()
        return info
