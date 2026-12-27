"""Uniform Dalitz-plot x truncated exponential decay-time sampling with a numpy Generator.

Dalitz variables: m2(KS pi-) = s_ab and m2(KS pi+) = s_bc with a = pi-, b = KS, c = pi+;
the boundary is :func:`aman_examples.phasespace.is_inside`. Decay times t/tau are drawn
from exp(-t) truncated to [t_min, t_max) (tau = 1), so rates are used relative to exp(-t).
"""

from __future__ import annotations

import numpy as np

from aman_examples.phasespace import is_inside


class DomainSampler:
    def __init__(self, masses, t_min: float, t_max: float) -> None:
        self.masses = tuple(float(m) for m in masses)  # (pi, KS, pi, D0)
        ma, mb, mc, md = self.masses
        self.range_ab = ((ma + mb) ** 2, (md - mc) ** 2)
        self.range_bc = ((mb + mc) ** 2, (md - ma) ** 2)
        self.t_min, self.t_max = float(t_min), float(t_max)

    def dalitz(self, size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        out_ab, out_bc, n = [], [], 0
        while n < size:
            m = int(1.25 * (size - n)) + 1000  # the Dalitz plot fills ~half of the box
            s_ab = rng.uniform(*self.range_ab, m)
            s_bc = rng.uniform(*self.range_bc, m)
            keep = is_inside(s_ab, s_bc, *self.masses)
            out_ab.append(s_ab[keep])
            out_bc.append(s_bc[keep])
            n += int(keep.sum())
        return np.concatenate(out_ab)[:size], np.concatenate(out_bc)[:size]

    def decay_time(self, size: int, rng: np.random.Generator) -> np.ndarray:
        fraction = -np.expm1(-(self.t_max - self.t_min))
        return self.t_min - np.log1p(-rng.uniform(size=size) * fraction)

    def __call__(self, size: int, rng: np.random.Generator):
        s_ab, s_bc = self.dalitz(size, rng)
        return s_ab, s_bc, self.decay_time(size, rng)
