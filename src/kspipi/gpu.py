"""JAX backend selection. Must be called before jax is imported anywhere.

USE_GPU=1 -> CUDA device GPU_ID; USE_GPU=0 -> CPU.
GPU_MEMORY_GROWTH=1 -> allocate GPU memory on demand instead of
reserving 75% of it at start-up (XLA_PYTHON_CLIENT_PREALLOCATE=false).
"""

from __future__ import annotations

import os
import sys


def configure_backend(use_gpu: bool, gpu_id: str = "0", memory_growth: bool = True) -> None:
    if "jax" in sys.modules:
        msg = "configure_backend() must run before jax is imported"
        raise RuntimeError(msg)
    if use_gpu:
        os.environ["JAX_PLATFORMS"] = "cuda"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    else:
        os.environ["JAX_PLATFORMS"] = "cpu"
    if memory_growth:
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    # float64 everywhere (TensorWaves would also enable it on first use)
    os.environ["JAX_ENABLE_X64"] = "1"


def configure_from_environment() -> None:
    growth = os.environ.get("GPU_MEMORY_GROWTH", "1")
    configure_backend(
        use_gpu=os.environ.get("USE_GPU", "0") == "1",
        gpu_id=os.environ.get("GPU_ID", "0"),
        memory_growth=growth == "1",
    )


def describe() -> str:
    import jax  # ruff: ignore[import-outside-top-level]

    return f"jax {jax.__version__}, devices {jax.devices()}, x64 {jax.config.jax_enable_x64}"
