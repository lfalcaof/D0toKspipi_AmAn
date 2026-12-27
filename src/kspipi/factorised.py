r"""Factorised approximation eps_DP(s) eps_t(t) of the v4 (SBI) acceptance.

Built from the same fitted function on the same physical domain:

    eps_DP(s) = int_W eps(s, t) e^{-t} dt / int_W e^{-t} dt      (truncated exponential)
    eps_t(t)  = < eps(s, t) >_s                                  (uniform phase space)

with W = [t_min, t_max). Then a sample with density e^{-t} eps_DP(s) eps_t(t) has the same
Dalitz-plot marginal and the same decay-time marginal as a sample with density
e^{-t} eps(s, t); only the time-Dalitz correlation is removed.

The v4 function is eps = sigma(L) T(t) / M_t with the logit L a polynomial in the features
q(s), r(s), z(t), u(t) (:mod:`aman_examples.parametric_acceptance`). It is rewritten here as
L = sum_ij C_ij(q, r) z^i u^j (coefficients collected with sympy from V4_TERMS), so that

- eps_DP is a Gauss-Legendre sum over t per event (``n_seg`` x ``n_nodes`` nodes);
- eps_t is T(t) times the Dalitz average of sigma(L), tabulated on a fine t grid from a
  fixed uniform Dalitz sample and interpolated with a cubic spline.

Both factors are scaled to a maximum <= 1 (``scale_dp``, ``scale_t``), so the product
can be used directly as an accept-reject probability; the overall scale is irrelevant
for the likelihood. Values above 1 raise an error (checked on every call).
"""

from __future__ import annotations

import numpy as np

CHUNK = 1 << 20


class V4Decomposed:
    """eps(s, t) of the v4 acceptance from the decomposition L = sum C_ij(q, r) z^i u^j."""

    def __init__(self, t_min: float = 0.5, t_max: float = 8.0) -> None:
        import sympy as sp  # ruff: ignore[import-outside-top-level]

        from aman_examples.acceptance import DEFAULT_MASSES  # ruff: ignore[import-outside-top-level]
        from aman_examples.parametric_acceptance import (  # ruff: ignore[import-outside-top-level]
            V4_CONSTANTS,
            V4_PARAMETERS,
            V4_TERMS,
            q,
            r,
            u,
            z,
        )

        from kspipi.acceptance import time_factor_majorant  # ruff: ignore[import-outside-top-level]

        self.t_min, self.t_max = float(t_min), float(t_max)
        self.p, self.c = dict(V4_PARAMETERS), dict(V4_CONSTANTS)
        logit = sp.expand(sum(sp.Float(self.p.get(n, 0.0), 17) * m for n, m in V4_TERMS.items()))
        poly = sp.Poly(logit, z, u)
        self.powers = [tuple(int(e) for e in mono) for mono in poly.monoms()]
        self._coeffs = [sp.lambdify((q, r), poly.coeff_monomial(z**i * u**j), "numpy")
                        for i, j in self.powers]
        m_pi, m_ks, m_d = DEFAULT_MASSES
        self.s_kpi = ((m_ks + m_pi) ** 2, (m_d - m_pi) ** 2)
        self.s_pipi = ((2 * m_pi) ** 2, (m_d - m_ks) ** 2)
        self.sum_m2 = m_d**2 + m_ks**2 + 2 * m_pi**2
        self.m_t = time_factor_majorant(self.p, self.t_min, self.t_max)

    @staticmethod
    def _x(s, lo_hi):
        lo, hi = lo_hi
        return (s - (lo + hi) / 2) / ((hi - lo) / 2)

    def coefficients(self, m2_kspim, m2_kspip, xp=np):
        """C_ij(q, r) per event, shape (P, N)."""
        qq = self._x(self.sum_m2 - m2_kspim - m2_kspip, self.s_pipi)
        rr = self._x(m2_kspip, self.s_kpi) - self._x(m2_kspim, self.s_kpi)
        return xp.stack([f(qq, rr) + 0.0 * qq for f in self._coeffs])

    def time_basis(self, t, xp=np):
        """z^i u^j per time, shape (P, K)."""
        zz = (t - self.c["t_mean"]) / self.c["t_std"]
        uu = xp.exp(-(t - self.c["t_min"]) / self.p["s"])
        return xp.stack([zz**i * uu**j for i, j in self.powers])

    def turn_on(self, t, xp=np):
        """T(t) / M_t (0 for t <= x0)."""
        p = self.p
        dt = t - p["x0"]
        safe = xp.where(dt > 0, dt, 1.0)
        value = safe ** p["a"] / (p["b"] + safe ** p["n"]) ** p["m"] * xp.exp(-p["beta"] * t)
        return xp.where(dt > 0, value, 0.0) / self.m_t

    def __call__(self, m2_kspim, m2_kspip, t):
        """eps(s, t) per event (numpy), the same normalisation as kspipi.acceptance 'sbi'."""
        c = self.coefficients(np.asarray(m2_kspim, float), np.asarray(m2_kspip, float))
        t = np.asarray(t, float)
        zz = (t - self.c["t_mean"]) / self.c["t_std"]
        uu = np.exp(-(t - self.c["t_min"]) / self.p["s"])
        logit = sum(c[k] * zz**i * uu**j for k, (i, j) in enumerate(self.powers))
        return self.turn_on(t) / (1 + np.exp(-logit))


class FactorisedV4:
    """eps_DP(s) eps_t(t), each scaled to a maximum <= 1 (see the module docstring)."""

    def __init__(self, t_min: float = 0.5, t_max: float = 8.0, n_seg: int = 16, n_nodes: int = 8,
                 n_grid: int = 1501, n_dalitz: int = 8_000_000, seed: int = 20261127) -> None:
        import jax  # ruff: ignore[import-outside-top-level]
        import jax.numpy as jnp  # ruff: ignore[import-outside-top-level]
        from scipy.interpolate import CubicSpline  # ruff: ignore[import-outside-top-level]

        from aman_examples.acceptance import DEFAULT_MASSES  # ruff: ignore[import-outside-top-level]
        from kspipi.phasespace import DomainSampler  # ruff: ignore[import-outside-top-level]

        self.v4 = V4Decomposed(t_min, t_max)
        self.t_min, self.t_max = float(t_min), float(t_max)
        self.settings = {"n_seg": n_seg, "n_nodes": n_nodes, "n_grid": n_grid,
                         "n_dalitz": n_dalitz, "seed": seed}
        # eps_DP: Gauss-Legendre nodes and weights e^{-t} T(t) / int_W e^{-t}
        x, w = np.polynomial.legendre.leggauss(n_nodes)
        edges = np.linspace(self.t_min, self.t_max, n_seg + 1)
        nodes = np.concatenate([lo + (x + 1) * (hi - lo) / 2 for lo, hi in zip(edges[:-1], edges[1:])])
        weights = np.concatenate([w * (hi - lo) / 2 for lo, hi in zip(edges[:-1], edges[1:])])
        z_norm = np.exp(-self.t_min) - np.exp(-self.t_max)
        self._dp_basis = jnp.asarray(self.v4.time_basis(nodes))
        self._dp_weights = jnp.asarray(weights * np.exp(-nodes) * self.v4.turn_on(nodes) / z_norm)

        @jax.jit
        def dp(coeffs):  # (P, N) -> (N,)
            return jax.nn.sigmoid(coeffs.T @ self._dp_basis) @ self._dp_weights

        self._dp = dp
        # eps_t: Dalitz average of sigma(L) on a t grid, from a fixed uniform Dalitz sample
        domain = DomainSampler((DEFAULT_MASSES[0], DEFAULT_MASSES[1], DEFAULT_MASSES[0], DEFAULT_MASSES[2]),
                               self.t_min, self.t_max)
        rng = np.random.Generator(np.random.PCG64(seed))
        grid = np.linspace(self.t_min, self.t_max, n_grid)
        grid_basis = jnp.asarray(self.v4.time_basis(grid))

        @jax.jit
        def mean_sigma(coeffs):  # (P, N) -> (K,) sums over events
            return jnp.sum(jax.nn.sigmoid(coeffs.T @ grid_basis), axis=0)

        total = np.zeros(n_grid)
        chunk = 1 << 18
        for _ in range(n_dalitz // chunk):
            s_m, s_p = domain.dalitz(chunk, rng)
            total += np.asarray(mean_sigma(jnp.asarray(self.v4.coefficients(s_m, s_p))))
        self.grid, self.mean_sigma = grid, total / (n_dalitz // chunk * chunk)
        self._spline = CubicSpline(grid, self.mean_sigma)
        # scales: maxima on the grid (eps_t) and on a uniform Dalitz sample (eps_DP), with margin
        fine = np.linspace(self.t_min, self.t_max, 20 * n_grid)
        self.scale_t = 1.0 / (1.001 * float(np.max(self._eps_t_raw(fine))))
        s_m, s_p = domain.dalitz(2_000_000, rng)
        self.scale_dp = 1.0 / (1.01 * float(np.max(self.eps_dp_raw(s_m, s_p))))

    def _eps_t_raw(self, t):
        return self.v4.turn_on(t) * self._spline(t)

    def eps_dp_raw(self, m2_kspim, m2_kspip) -> np.ndarray:
        """eps_DP(s) in the normalisation of eps (time average of eps / M_t)."""
        import jax.numpy as jnp  # ruff: ignore[import-outside-top-level]

        from kspipi.jaxutil import padded_size  # ruff: ignore[import-outside-top-level]

        m2_kspim, m2_kspip = np.asarray(m2_kspim, float), np.asarray(m2_kspip, float)
        n = len(m2_kspim)
        out = np.empty(n)
        for start in range(0, n, CHUNK):
            sl = slice(start, start + CHUNK)
            size = min(n, start + CHUNK) - start
            pad = padded_size(size) - size
            a = np.concatenate([m2_kspim[sl], np.full(pad, m2_kspim[sl][0])])
            b = np.concatenate([m2_kspip[sl], np.full(pad, m2_kspip[sl][0])])
            out[sl] = np.asarray(self._dp(jnp.asarray(self.v4.coefficients(a, b))))[:size]
        return out

    def eps_t_raw(self, t) -> np.ndarray:
        """eps_t(t) in the normalisation of eps (Dalitz average of eps)."""
        return self._eps_t_raw(np.asarray(t, float))

    def __call__(self, m2_kspim, m2_kspip, t) -> np.ndarray:
        value = self.scale_dp * self.eps_dp_raw(m2_kspim, m2_kspip) * self.scale_t * self.eps_t_raw(t)
        if value.size and value.max() > 1:
            msg = f"factorised acceptance above 1 ({value.max():.6f}): increase the scale margins"
            raise RuntimeError(msg)
        return value

    def describe(self) -> dict:
        return {**self.settings, "scale_dp": self.scale_dp, "scale_t": self.scale_t}
