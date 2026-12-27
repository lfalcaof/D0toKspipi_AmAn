r"""Amplitude models of D0 -> KS pi+ pi-: analytic Belle 2018 or the binned belle_cache.

``belle2018``
    The analytic model of :mod:`aman_examples.d02kspipi` (BaBar 2008 parametrisation,
    Belle 2018 couplings and lineshapes; agrees with the Belle C++ code to 1e-9). It is
    written as a linear basis, A = sum_k c_k B_k, with one basis amplitude per active
    component; the K-matrix has no coupling (coefficient fixed to 1, its production
    parameters inside B). Components can be switched off.

``belle_cache``
    The Belle C++ amplitude on a 500 x 500 grid in (m2(KS pi-), m2(KS pi+))
    (``belle_cache.root``), looked up in the bin of each event, i.e. piecewise
    constant. No couplings and no switches: no Dalitz fit.

In both models A_bar(m2-, m2+) = A(m2+, m2-) (no direct CP violation).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

COMPONENTS = (
    "rho770", "Kstar892minus", "Kstarzero1430minus", "Kstartwo1430minus",
    "Kstar1410minus", "Kstar1680minus", "Kstar892plus", "Kstarzero1430plus",
    "Kstartwo1430plus", "Kstar1410plus", "Kstar1680plus", "omega", "ftwo1270",
    "rho1450", "Kmatrix",
)
UNCOUPLED = ("Kmatrix",)
MODELS = ("belle2018", "belle_cache")
BELLE_CACHE = Path(__file__).resolve().parents[2] / "tests" / "data" / "belle_cache.root"
#: Events per chunk when the amplitude is built from the basis (memory: K x CHUNK complex)
CHUNK = 1 << 21


def parse_switches(text: str | None) -> dict[str, bool]:
    """``"rho770=1,omega=0,..."`` (missing components are on) -> {component: on}."""
    switches = dict.fromkeys(COMPONENTS, True)
    for item in (text or "").replace(" ", "").split(","):
        if not item:
            continue
        name, _, value = item.partition("=")
        if name not in switches:
            msg = f"Unknown component {name!r}; known: {', '.join(COMPONENTS)}"
            raise ValueError(msg)
        switches[name] = value.lower() in {"1", "true", "on", "yes"}
    return switches


def parse_couplings(text: str | None) -> dict[str, complex]:
    """``{"omega": [re, im], ...}`` as JSON text (or a path to a JSON file)."""
    if not text:
        return {}
    text = text.strip()
    raw = json.loads(text if text.startswith("{") else Path(text).read_text())
    return {k: complex(*v) if isinstance(v, list) else complex(v) for k, v in raw.items()}


@dataclass
class AmplitudeModel:
    """An amplitude model with its component switches and couplings (see module docstring)."""

    name: str = "belle2018"
    switches: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(COMPONENTS, True))
    reference: str = "auto"
    couplings: dict[str, complex] = field(default_factory=dict)
    cache_file: Path = BELLE_CACHE

    def __post_init__(self) -> None:
        if self.name not in MODELS:
            msg = f"AMPLITUDE_MODEL must be one of {MODELS}, not {self.name!r}"
            raise ValueError(msg)
        if self.name == "belle_cache":
            off = [k for k, on in self.switches.items() if not on]
            if off:
                msg = f"belle_cache is a fixed model: components cannot be switched off ({off})"
                raise ValueError(msg)
            self._load_cache()
            self.active = []
            self.default_couplings = {}
            return
        self._build_analytic()

    # ------------------------------------------------------------------ analytic model
    def _build_analytic(self) -> None:
        from tensorwaves.data.transform import SympyDataTransformer  # ruff: ignore[import-outside-top-level]

        from aman_examples.d02kspipi import formulate_model  # ruff: ignore[import-outside-top-level]

        model = formulate_model()
        self.masses = [model.parameter_defaults[model.masses[k]] for k in ("pi", "KS", "pi", "D")]
        self.active = [c for c in COMPONENTS if self.switches[c]]
        if not self.active:
            raise ValueError("No active component")
        coupled = [c for c in self.active if c not in UNCOUPLED]
        if self.reference == "auto":
            self.reference = "rho770" if "rho770" in coupled else coupled[0]
        if self.reference not in coupled:
            msg = f"REFERENCE_COMPONENT {self.reference!r} is not an active coupled component"
            raise ValueError(msg)
        self.default_couplings = {
            c: complex(model.parameter_defaults[model.couplings[c]]) for c in coupled
        }
        unknown = set(self.couplings) - set(coupled)
        if unknown:
            msg = f"Couplings given for inactive or uncoupled components: {sorted(unknown)}"
            raise ValueError(msg)
        self.couplings = {**self.default_couplings, **self.couplings}
        defaults = model.parameter_defaults
        expressions = {
            f"B_{c}": model.components[c].doit().xreplace(defaults) for c in self.active
        }
        self._transformer = SympyDataTransformer.from_sympy(expressions, backend="jax")
        self._keys = list(expressions)

    def free_components(self) -> list[str]:
        """Couplings floated in a Dalitz fit: coupled, active, not the reference, nonzero."""
        return [
            c for c, v in self.default_couplings.items() if c != self.reference and v != 0
        ]

    def coefficients(self, couplings: dict[str, complex] | None = None) -> np.ndarray:
        """Coefficient vector c (order of ``self.active``); the K-matrix has 1."""
        values = {**self.couplings, **(couplings or {})}
        return np.array([1.0 + 0j if c in UNCOUPLED else values[c] for c in self.active])

    def basis(self, m2_kspim: np.ndarray, m2_kspip: np.ndarray) -> np.ndarray:
        """Basis amplitudes B_k, shape (K, N), complex128."""
        if self.name != "belle2018":
            raise ValueError("The belle_cache model has no linear basis (no Dalitz fit)")
        from kspipi.jaxutil import evaluate  # ruff: ignore[import-outside-top-level]

        columns = {"m2_kspim": np.asarray(m2_kspim, float), "m2_kspip": np.asarray(m2_kspip, float)}
        return evaluate(self._transformer, columns, keys=self._keys, dtype=complex)

    # ------------------------------------------------------------------ belle_cache
    def _load_cache(self) -> None:
        import uproot  # ruff: ignore[import-outside-top-level]

        with uproot.open(self.cache_file) as f:
            amp, xb, yb = f["histo_amplitude"].to_numpy()
            phase, _, _ = f["histo_phase"].to_numpy()
        self._grid = amp * np.exp(1j * phase)
        self._x0, self._dx, self._nx = xb[0], xb[1] - xb[0], len(xb) - 1
        self._y0, self._dy, self._ny = yb[0], yb[1] - yb[0], len(yb) - 1
        from particle.particle import literals as lp  # ruff: ignore[import-outside-top-level]

        m_pi, m_ks, m_d = lp.pi_plus.mass / 1e3, lp.K_S_0.mass / 1e3, lp.D_0.mass / 1e3
        self.masses = [m_pi, m_ks, m_pi, m_d]

    def _lookup(self, m2_kspim: np.ndarray, m2_kspip: np.ndarray) -> np.ndarray:
        ix = np.clip(np.floor((m2_kspim - self._x0) / self._dx).astype(int), 0, self._nx - 1)
        iy = np.clip(np.floor((m2_kspip - self._y0) / self._dy).astype(int), 0, self._ny - 1)
        return self._grid[ix, iy]

    # ------------------------------------------------------------------ common
    def amplitude(self, m2_kspim, m2_kspip, couplings: dict[str, complex] | None = None) -> np.ndarray:
        """A(m2-, m2+), complex128."""
        m2_kspim, m2_kspip = np.asarray(m2_kspim, float), np.asarray(m2_kspip, float)
        if self.name == "belle_cache":
            return self._lookup(m2_kspim, m2_kspip)
        c = self.coefficients(couplings)
        n = len(m2_kspim)
        out = np.empty(n, dtype=complex)
        for start in range(0, n, CHUNK):
            sl = slice(start, start + CHUNK)
            out[sl] = c @ self.basis(m2_kspim[sl], m2_kspip[sl])
        return out

    def amplitudes(self, m2_kspim, m2_kspip, couplings=None) -> tuple[np.ndarray, np.ndarray]:
        """(A, A_bar) with A_bar(m2-, m2+) = A(m2+, m2-)."""
        return (
            self.amplitude(m2_kspim, m2_kspip, couplings),
            self.amplitude(m2_kspip, m2_kspim, couplings),
        )

    def describe(self) -> dict:
        """JSON-able description (for metadata and cache keys)."""
        info = {"model": self.name}
        if self.name == "belle_cache":
            info["cache_file"] = str(self.cache_file)
        else:
            info["active"] = self.active
            info["reference"] = self.reference
            info["couplings"] = {k: [v.real, v.imag] for k, v in self.couplings.items()}
        return info

    def key(self) -> str:
        """Short hash identifying the amplitude values (model, switches, couplings)."""
        text = json.dumps(self.describe(), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:12]
