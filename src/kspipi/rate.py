r"""Time-dependent rate with D0-D0bar mixing, relative to exp(-t/tau) (tau = 1).

Conventions (as :mod:`aman_examples.mixing`):
D_{1,2} = p D0 +- q D0bar, x = (m1 - m2)/Gamma, y = (Gamma1 - Gamma2)/(2 Gamma),

    D0 tag:     direct = A,     mixed = (q/p) A_bar
    D0bar tag:  direct = A_bar, mixed = (p/q) A
    a_{1,2} = (direct +- mixed) / 2
    I_rel(t) = |a1|^2 e^{-y t} + |a2|^2 e^{+y t} + 2 Re(a1 a2^* e^{-i x t})

which equals |M(t)|^2 e^{+t}. To first order, for D0 and q/p = 1:
I_rel = |A|^2 + t (-y Re(A^* A_bar) + x Im(A^* A_bar)).
"""

from __future__ import annotations

import numpy as np


def rate_numpy(a, a_bar, t, x, y, qop_abs=1.0, qop_phase=0.0, *, tag="D0"):
    qp = qop_abs * np.exp(1j * qop_phase)
    direct, mixed = (a, qp * a_bar) if tag == "D0" else (a_bar, a / qp)
    a1, a2 = (direct + mixed) / 2, (direct - mixed) / 2
    return (np.abs(a1) ** 2 * np.exp(-y * t) + np.abs(a2) ** 2 * np.exp(y * t)
            + 2 * np.real(a1 * np.conj(a2) * np.exp(-1j * x * t)))


def rate_jax(a, a_bar, t, x, y, qop_abs, qop_phase, tag="D0"):
    import jax.numpy as jnp  # ruff: ignore[import-outside-top-level]

    qp = qop_abs * jnp.exp(1j * qop_phase)
    direct, mixed = (a, qp * a_bar) if tag == "D0" else (a_bar, a / qp)
    a1, a2 = (direct + mixed) / 2, (direct - mixed) / 2
    return (jnp.abs(a1) ** 2 * jnp.exp(-y * t) + jnp.abs(a2) ** 2 * jnp.exp(y * t)
            + 2 * jnp.real(a1 * jnp.conj(a2) * jnp.exp(-1j * x * t)))


def rate_bound(a, a_bar, x, y, qop_abs, t_max) -> np.ndarray:
    """Upper bound of I_rel over t in [0, t_max], per event (both tags).

    |a1|, |a2| <= (|A| + r|A_bar|)/2 with r = max(|q/p|, |p/q|), and
    I_rel <= (|a1| e^{-yt/2} + |a2| e^{yt/2})^2 <= (|A| + r|A_bar|)^2 e^{|y| t_max}.
    """
    r = max(qop_abs, 1 / qop_abs)
    return (np.abs(a) + r * np.abs(a_bar)) ** 2 * np.exp(abs(y) * t_max)
