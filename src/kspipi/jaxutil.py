"""Evaluate jax-backed TensorWaves functions on arrays padded to fixed sizes.

jax compiles once per array shape and each new shape costs seconds, more than evaluating
10^6 events. Inputs are therefore cut into chunks of CHUNK events and each chunk padded
(with copies of its first event) to a power of two >= MIN_SIZE.
"""

from __future__ import annotations

import numpy as np

CHUNK = 1 << 21  # 2097152
MIN_SIZE = 1 << 14


def padded_size(size: int) -> int:
    return max(MIN_SIZE, 1 << (size - 1).bit_length())


def evaluate(function, columns: dict[str, np.ndarray], keys=None, dtype=float, chunk: int = CHUNK):
    """Call ``function`` (DataSample -> array, or -> dict of arrays when ``keys`` is given).

    Returns an array of shape (N,) or, with ``keys``, (len(keys), N).
    """
    n = len(next(iter(columns.values())))
    out = np.empty((n,) if keys is None else (len(keys), n), dtype=dtype)
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        size = min(n, start + chunk) - start
        pad = padded_size(size) - size
        inputs = {
            k: np.concatenate([np.asarray(v[sl], dtype=float), np.full(pad, float(v[sl][0]))])
            for k, v in columns.items()
        }
        result = function(inputs)
        if keys is None:
            out[sl] = np.asarray(result, dtype=dtype)[:size]
        else:
            for i, key in enumerate(keys):
                values = np.broadcast_to(np.asarray(result[key], dtype=dtype), (size + pad,))
                out[i, sl] = values[:size]
    return out
