"""Sample files: ``<name>.npy`` with columns (m2(KS pi-), m2(KS pi+), t/tau), float64, and
``<name>.json`` with the generation settings (truth, seeds, model, acceptance, ...).

Two-flavour toys have two more columns, flav (+1 D0, -1 D0bar) and pipi_asymm; with secondaries
also secondary (0 / 1) and t_true (D decay time; t/tau is the measured one). Samples from
another generator can be fitted if they have the same columns; the truth is read from the keys
x, y, qop, qop_phase and tag of the .json.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

COLUMNS = ["m2KsPiMinus", "m2KsPiPlus", "t_over_tau"]
REPO = Path(__file__).resolve().parents[2]


def git_commit() -> str:
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save(path: Path, data: np.ndarray, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".npy"), np.ascontiguousarray(data, dtype=np.float64))
    meta = {"columns": COLUMNS, "git_commit": git_commit(), **meta}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def load(path: Path, n_max: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(m2(KS pi-), m2(KS pi+), t/tau) of the first n_max events (all if None)."""
    data = np.load(Path(path), mmap_mode="r")
    if data.ndim != 2 or data.shape[1] < 3:  # ruff: ignore[magic-value-comparison]
        msg = f"{path}: expected an (N, 3) array, got {data.shape}"
        raise ValueError(msg)
    data = np.asarray(data[:n_max, :3], dtype=np.float64)
    return data[:, 0], data[:, 1], data[:, 2]


def metadata(path: Path) -> dict:
    meta_path = Path(path).with_suffix(".json")
    return json.loads(meta_path.read_text()) if meta_path.exists() else {}


def truth(path: Path) -> dict[str, float]:
    """Mixing truth and tag from the metadata (empty if unknown)."""
    m = metadata(path)
    out = {}
    for name, key in (("x_mix", "x"), ("y_mix", "y"), ("qp_abs", "qop"), ("qp_phi", "qop_phase")):
        if key in m:
            out[name] = float(m[key])
    out["tag"] = m.get("tag", "D0")
    return out
