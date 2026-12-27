r"""Time-dependent mixing fit of x, y, |q/p|, arg(q/p), with fixed amplitudes
(:func:`fit`) or with the couplings floated together with the mixing parameters
(:func:`fit_couplings_and_mixing`).

The amplitudes A and A_bar of the data and of the normalisation sample are computed once
(the mixing "cache": complex columns kept on the device) and the rate is a small function
of the mixing parameters (:func:`kspipi.rate.rate_jax`):

    NLL(x, y, q/p) = - sum_data log I_rel  +  N_data log( mean_norm I_rel )

The normalisation sample is uniform in the Dalitz plot, exp(-t) in time and contains the
same acceptance as the data, so the mean is proportional to the integral of
I_rel exp(-t) eps (the data terms log eps - t do not depend on the parameters).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from minimize import minimise

PARAMETERS = ("x_mix", "y_mix", "qp_abs", "qp_phi")


@dataclass
class MixingSettings:
    floating: list[str]
    init: dict[str, float]
    limits: dict[str, tuple[float, float]]
    use_hesse: bool = True


def make_nll(data, norm, tag: str):
    """data, norm: (A, A_bar, t) as jax arrays."""
    import jax.numpy as jnp  # ruff: ignore[import-outside-top-level]

    from kspipi.rate import rate_jax  # ruff: ignore[import-outside-top-level]

    n_data = data[2].shape[0]

    def nll(p):
        x, y, qa, qphi = p[0], p[1], p[2], p[3]
        i_data = rate_jax(*data, x, y, qa, qphi, tag)
        i_norm = rate_jax(*norm, x, y, qa, qphi, tag)
        return n_data * jnp.log(jnp.mean(i_norm)) - jnp.sum(jnp.log(i_data))

    return nll


def fit(data, norm, tag: str, settings: MixingSettings) -> dict:
    import jax.numpy as jnp  # ruff: ignore[import-outside-top-level]

    to_device = lambda cols: tuple(jnp.asarray(c) for c in cols)  # noqa: E731
    nll = make_nll(to_device(data), norm, tag)
    fixed = [p for p in PARAMETERS if p not in settings.floating]
    result = minimise(nll, list(PARAMETERS), settings.init, settings.limits, fixed,
                      settings.use_hesse)
    result["tag"] = tag
    result["n_data"] = int(len(data[2]))
    result["n_norm"] = int(norm[2].shape[0])
    if result["covariance"] and {"x_mix", "y_mix"} <= set(result["free"]):
        i, j = result["free"].index("x_mix"), result["free"].index("y_mix")
        c = np.asarray(result["covariance"])
        result["corr_xy"] = float(c[i, j] / np.sqrt(c[i, i] * c[j, j]))
    return result


# --------------------------------------------------------------------------- couplings and mixing
def fit_couplings_and_mixing(model, data, norm, tag: str, settings: MixingSettings,
                     init_couplings: dict[str, complex], limit: float | None = None) -> dict:
    r"""Mixing parameters and couplings floated together (AMP_PARS_MODE=fit_couplings_and_mixing).

    data, norm: (B, B_bar, t) with the basis B (K x N) at (m2-, m2+) and B_bar at the
    swapped point, so that A = c . B and A_bar = c . B_bar (the conjugate amplitude of
    :meth:`AmplitudeModel.amplitudes`). The couplings of ``model.free_components()`` float
    (real and imaginary parts). The reference stays fixed (overall scale and phase); the
    K-matrix also stays fixed (coefficient 1, production parameters at the generation
    values inside its basis amplitude): an extra assumption, kept for simplicity. The likelihood is that of :func:`make_nll` with A and
    A_bar recomputed from c at every call.
    """
    import jax.numpy as jnp  # ruff: ignore[import-outside-top-level]

    from kspipi.rate import rate_jax  # ruff: ignore[import-outside-top-level]

    free = model.free_components()
    idx = jnp.asarray([model.active.index(c) for c in free])
    base = jnp.asarray(model.coefficients())
    arrays = tuple(jnp.asarray(v) for v in (*data, *norm))
    n_data = arrays[2].shape[0]
    n_norm = arrays[5].shape[0]
    n_mix = len(PARAMETERS)

    def nll(p, b, b_bar, t, nb, nb_bar, nt):
        x, y, qa, qphi = p[0], p[1], p[2], p[3]
        c = base.at[idx].set(p[n_mix::2] + 1j * p[n_mix + 1::2])
        i_data = rate_jax(c @ b, c @ b_bar, t, x, y, qa, qphi, tag)
        i_norm = rate_jax(c @ nb, c @ nb_bar, nt, x, y, qa, qphi, tag)
        return n_data * jnp.log(jnp.mean(i_norm)) - jnp.sum(jnp.log(i_data))

    coupling_names = [f"{comp}_{part}" for comp in free for part in ("re", "im")]
    names = list(PARAMETERS) + coupling_names
    start = {**model.couplings, **init_couplings}
    init = dict(settings.init)
    for comp in free:
        init[f"{comp}_re"], init[f"{comp}_im"] = start[comp].real, start[comp].imag
    limits = dict(settings.limits)
    if limit:
        limits.update({n: (-limit, limit) for n in coupling_names})
    fixed = [p for p in PARAMETERS if p not in settings.floating]
    result = minimise(nll, names, init, limits, fixed, settings.use_hesse, args=arrays)
    result["tag"] = tag
    result["n_data"] = int(n_data)
    result["n_norm"] = int(n_norm)
    result["couplings"] = {
        comp: [result["values"][f"{comp}_re"], result["values"][f"{comp}_im"]] for comp in free
    }
    result["coupling_errors"] = {
        comp: [result["errors"][f"{comp}_re"], result["errors"][f"{comp}_im"]] for comp in free
    }
    if result["covariance"] and {"x_mix", "y_mix"} <= set(result["free"]):
        i, j = result["free"].index("x_mix"), result["free"].index("y_mix")
        c = np.asarray(result["covariance"])
        result["corr_xy"] = float(c[i, j] / np.sqrt(c[i, i] * c[j, j]))
    return result


# --------------------------------------------------------------------------- several samples
def fit_parts(parts: list[dict], settings: MixingSettings, model=None,
              init_couplings: dict[str, complex] | None = None, limit: float | None = None) -> dict:
    r"""Joint fit of several samples sharing the mixing parameters (and couplings), e.g. the
    D0 and D0bar events of one toy, each with its own normalisation:

        NLL = sum_k [ N_k log( sum_norm w_k I_k / sum_norm w_k ) - sum_data_k log I_k ]

    parts[k]: {"tag", "data": (A, A_bar, t), "norm": (A, A_bar, t), "w_norm": weights or None}
    with fixed couplings (``model`` None); with ``model`` the couplings float and "data",
    "norm" hold the bases (B, B_bar, t) as in :func:`fit_couplings_and_mixing`.
    The weights carry an acceptance factor that is not in the normalisation sample (the
    flavour-dependent pi pi factor of the Run 2 toys); the weighted mean is still an
    unbiased Monte Carlo estimate of the normalisation integral.
    """
    import jax.numpy as jnp  # ruff: ignore[import-outside-top-level]

    from kspipi.rate import rate_jax  # ruff: ignore[import-outside-top-level]

    tags = [p["tag"] for p in parts]
    arrays = []
    for p in parts:
        w = p.get("w_norm")
        w = jnp.ones(p["norm"][2].shape[0]) if w is None else jnp.asarray(w)
        arrays += [jnp.asarray(v) for v in (*p["data"], *p["norm"])] + [w]
    arrays = tuple(arrays)
    n_mix = len(PARAMETERS)
    names = list(PARAMETERS)
    init = dict(settings.init)
    limits = dict(settings.limits)
    if model is not None:
        free = model.free_components()
        idx = jnp.asarray([model.active.index(c) for c in free])
        base = jnp.asarray(model.coefficients())
        coupling_names = [f"{comp}_{part}" for comp in free for part in ("re", "im")]
        names += coupling_names
        start = {**model.couplings, **(init_couplings or {})}
        for comp in free:
            init[f"{comp}_re"], init[f"{comp}_im"] = start[comp].real, start[comp].imag
        if limit:
            limits.update({n: (-limit, limit) for n in coupling_names})

    def nll(p, *arrs):
        x, y, qa, qphi = p[0], p[1], p[2], p[3]
        if model is not None:
            c = base.at[idx].set(p[n_mix::2] + 1j * p[n_mix + 1::2])
        total = 0.0
        for k, tag in enumerate(tags):
            b, b_bar, t, nb, nb_bar, nt, w = arrs[7 * k: 7 * k + 7]
            if model is not None:
                b, b_bar, nb, nb_bar = c @ b, c @ b_bar, c @ nb, c @ nb_bar
            i_data = rate_jax(b, b_bar, t, x, y, qa, qphi, tag)
            i_norm = rate_jax(nb, nb_bar, nt, x, y, qa, qphi, tag)
            total = total + t.shape[0] * jnp.log(jnp.sum(w * i_norm) / jnp.sum(w)) - jnp.sum(jnp.log(i_data))
        return total

    fixed = [p for p in PARAMETERS if p not in settings.floating]
    result = minimise(nll, names, init, limits, fixed, settings.use_hesse, args=arrays)
    result["tag"] = "+".join(tags)
    result["n_data"] = int(sum(p["data"][2].shape[0] for p in parts))
    result["n_data_parts"] = [int(p["data"][2].shape[0]) for p in parts]
    result["n_norm"] = int(parts[0]["norm"][2].shape[0])
    if model is not None:
        result["couplings"] = {c: [result["values"][f"{c}_re"], result["values"][f"{c}_im"]] for c in free}
        result["coupling_errors"] = {c: [result["errors"][f"{c}_re"], result["errors"][f"{c}_im"]] for c in free}
    if result["covariance"] and {"x_mix", "y_mix"} <= set(result["free"]):
        i, j = result["free"].index("x_mix"), result["free"].index("y_mix")
        cov = np.asarray(result["covariance"])
        result["corr_xy"] = float(cov[i, j] / np.sqrt(cov[i, i] * cov[j, j]))
    return result
