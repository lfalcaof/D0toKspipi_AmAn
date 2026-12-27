r"""Time-integrated Dalitz-plot fit of the complex couplings (analytic belle2018 model).

A = sum_k c_k B_k (one basis amplitude per active component, K-matrix coefficient 1).
With the basis on the data (K x N) and the Gram matrix of the normalisation sample,
G_kl = mean_norm conj(B_k) B_l, the likelihood is

    NLL(c) = - sum_data log |c . B|^2  +  N_data log( c^dagger G c )

G is computed once per normalisation sample and set of active components (the Dalitz
"cache", also stored on disk next to the normalisation sample) and reused for all seeds.

The decay time is integrated over: the PDF |A|^2 is exact for x = y = 0; for nonzero
mixing the time-integrated rate differs at O(x, y).
Floated: real and imaginary parts of the couplings of the active components, except the
reference (fixed) and couplings that are 0 in the model (K*(1680)+).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from minimize import minimise


def gram_matrix(model, norm_path: Path, m2_kspim, m2_kspip, chunk: int = 1 << 21) -> np.ndarray:
    """Gram matrix on the normalisation sample, cached in <norm>.gram_<key>.npz."""
    # key: active components, number of events and the file itself (size, modification time),
    # so that a regenerated normalisation sample never reuses an old matrix
    stat = Path(norm_path).stat()
    key = hashlib.sha256(json.dumps({"active": model.active, "n": len(m2_kspim),
                                     "file": [stat.st_size, stat.st_mtime_ns]}).encode()).hexdigest()[:12]
    cache = Path(norm_path).with_suffix(f".gram_{key}.npz")
    if cache.exists():
        stored = np.load(cache)
        if list(stored["active"]) == model.active:
            print(f"    Dalitz cache: Gram matrix read from {cache}")
            return stored["gram"]
    gram = np.zeros((len(model.active),) * 2, dtype=complex)
    n = len(m2_kspim)
    for start in range(0, n, chunk):
        b = model.basis(m2_kspim[start:start + chunk], m2_kspip[start:start + chunk])
        gram += b.conj() @ b.T
    gram /= n
    try:
        np.savez(cache, gram=gram, active=np.array(model.active))
        print(f"    Dalitz cache: Gram matrix written to {cache}")
    except OSError as error:
        print(f"    Dalitz cache: not written ({error})")
    return gram


def parameter_names(model) -> list[str]:
    return [f"{c}_{part}" for c in model.free_components() for part in ("re", "im")]


def fit(model, data_basis: np.ndarray, gram: np.ndarray, init: dict[str, complex] | None = None,
        limit: float | None = None, use_hesse: bool = True) -> dict:
    import jax.numpy as jnp  # ruff: ignore[import-outside-top-level]

    free = model.free_components()
    index = [model.active.index(c) for c in free]
    base = jnp.asarray(model.coefficients())
    b = jnp.asarray(data_basis)
    g = jnp.asarray(gram)
    n_data = data_basis.shape[1]
    idx = jnp.asarray(index)

    def nll(p):
        c = base.at[idx].set(p[0::2] + 1j * p[1::2])
        norm = jnp.real(jnp.conj(c) @ g @ c)
        return n_data * jnp.log(norm) - jnp.sum(jnp.log(jnp.abs(c @ b) ** 2))

    start = {**model.couplings, **(init or {})}
    names = parameter_names(model)
    init_values = {}
    for comp in free:
        init_values[f"{comp}_re"] = start[comp].real
        init_values[f"{comp}_im"] = start[comp].imag
    limits = {n: (-limit, limit) for n in names} if limit else None
    result = minimise(nll, names, init_values, limits, use_hesse=use_hesse)
    result["couplings"] = {
        comp: [result["values"][f"{comp}_re"], result["values"][f"{comp}_im"]] for comp in free
    }
    result["n_data"] = int(n_data)
    result["reference"] = model.reference
    return result
