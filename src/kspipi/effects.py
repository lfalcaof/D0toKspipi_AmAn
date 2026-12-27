r"""Experimental effects of the toys, read from an option file (YAML) chosen by the user.

The code knows only how to apply an effect; which effects, with which maps, is in the option
file. The files in ``options/`` use the maps in ``inputs/``; any other map can be given. Toys, normalisation samples and the fit
read the same kind of file, so a wrong acceptance or an imperfect correction in the fit is
just another option file. Example (all keys: ``options/README.md``)::

    format: 1
    name: my_effects
    maps_dir: ../my_maps
    time_window: [0.5, 8.0]
    frame: cp_conjugated
    acceptance:                       # product of maps
      - {file: dalitz.root, histogram: h, axes: [m2_kspip, m2_kspim]}
      - {file: time.root, histogram: h, axes: [t], normalise: max}
    pipi_asymmetry: {file: a.root, histogram: h, axes: [m2_pipi, abs_cos_theta, t],
                     interpolation: linear, sign: cos_theta, scale: 1.0}
    secondaries: {fraction: 0.04, extra_time: 0.6}

Instead of a map, an item of ``acceptance`` can be a parametric model of
:mod:`kspipi.acceptance`: ``{model: sbi}`` or ``{model: factorised}``.

Density of the toys: rate(s, t; flavour) x exp(-t) x eps(s, t) x (1 - flav q(s, t)), eps the
product of the acceptance items and q the asymmetry (flav = +1 for D0, -1 for D0bar).

Secondaries (D from b-hadron decays): ``fraction`` of the events of the toy. Their decay time is
measured from the primary vertex, t = t_D + u, with u the time added by the b hadron, exponential with
mean ``extra_time`` (units of tau). They mix during t_D, while eps, q and the time window apply to t.
They enter the toys only: normalisation samples and the fit always describe prompt decays.

Frame ``cp_conjugated``: D0bar events are stored with s+ <-> s- swapped, and eps and q are
functions of the stored point (the convention of ``Fitter/run_fit.py`` for two-flavour samples).
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import cache
from pathlib import Path

import numpy as np

FORMAT = 1
FRAME = "cp_conjugated"
CHUNK = 250_000  # large temporary arrays are slow when several processes run
# masses of the m2_pipi and cos_theta axes of the default maps
M_D, M_KS, M_PI = 1.86483, 0.497611, 0.13957039

TOP_KEYS = {"format", "name", "description", "maps_dir", "time_window", "frame", "acceptance", "pipi_asymmetry",
            "secondaries"}
MODELS = ("sbi", "factorised")
MAP_KEYS = {"file", "histogram", "axes", "interpolation", "normalise", "md5", "source"}
ASYMMETRY_KEYS = MAP_KEYS - {"normalise"} | {"sign", "scale"}
AXES = ("m2_kspip", "m2_kspim", "m2_pipi", "cos_theta", "abs_cos_theta", "t")


class OptionError(ValueError):
    """Error in an option file."""


def bin_centres(edges: np.ndarray) -> np.ndarray:
    return 0.5 * (edges[1:] + edges[:-1])


def multilinear(values: np.ndarray, centres: list[np.ndarray], points: list[np.ndarray]) -> np.ndarray:
    """Multilinear interpolation on a regular grid of bin centres, clamped at the outer centres."""
    idx, frac = [], []
    for c, x in zip(centres, points, strict=True):
        x = np.clip(np.asarray(x, dtype=float), c[0], c[-1])
        i = np.clip(np.searchsorted(c, x, side="right") - 1, 0, len(c) - 2)
        idx.append(i)
        frac.append((x - c[i]) / (c[i + 1] - c[i]))
    out = np.zeros(len(idx[0]))
    for corner in np.ndindex(*(2,) * len(idx)):
        w = np.ones(len(out))
        for d, k in enumerate(corner):
            w *= frac[d] if k else 1.0 - frac[d]
        out += w * values[tuple(i + k for i, k in zip(idx, corner, strict=True))]
    return out


def pipi_variables(m2_kspim, m2_kspip) -> tuple[np.ndarray, np.ndarray]:
    """m2(pi pi) and cos theta = (s+ - s-) / (4 p_pi p_KS) in the pi pi rest frame."""
    sm, sp = np.asarray(m2_kspim, dtype=float), np.asarray(m2_kspip, dtype=float)
    q = M_D**2 + M_KS**2 + 2 * M_PI**2 - sp - sm
    with np.errstate(invalid="ignore", divide="ignore"):
        p_pi = np.sqrt(np.clip(q / 4 - M_PI**2, 0, None))
        p_ks = np.sqrt(np.clip((M_D**2 - M_KS**2 - q) ** 2 - 4 * q * M_KS**2, 0, None)) / (2 * np.sqrt(q))
        cos = np.clip((sp - sm) / (4 * p_pi * p_ks), -1.0, 1.0)
    return q, np.nan_to_num(cos)


def coordinates(axes: list[str], s_m, s_p, t) -> list[np.ndarray]:
    """Values of the map axes at the given points."""
    known = {"m2_kspim": s_m, "m2_kspip": s_p, "t": t}
    if set(axes) - set(known):
        known["m2_pipi"], known["cos_theta"] = pipi_variables(s_m, s_p)
        known["abs_cos_theta"] = np.abs(known["cos_theta"])
    return [known[a] for a in axes]


@cache
def md5sum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def _check_keys(section: str, options: dict, allowed: set[str], required: set[str]) -> None:
    if not isinstance(options, dict):
        msg = f"{section}: expected a mapping, got {type(options).__name__}"
        raise OptionError(msg)
    if unknown := set(options) - allowed:
        msg = f"{section}: unknown option(s) {sorted(unknown)}; allowed: {sorted(allowed)}"
        raise OptionError(msg)
    if missing := required - set(options):
        msg = f"{section}: missing option(s) {sorted(missing)}"
        raise OptionError(msg)


class Map:
    """Histogram (TH1/TH2/TH3) of a ROOT file as a function of the event variables."""

    def __init__(self, section: str, options: dict, maps_dir: Path) -> None:
        import uproot  # ruff: ignore[import-outside-top-level]

        _check_keys(section, options, MAP_KEYS, {"file", "histogram", "axes"})
        self.axes = list(options["axes"])
        self.interpolation = options.get("interpolation", "bin")
        self.normalise = options.get("normalise", "none")
        if bad := [a for a in self.axes if a not in AXES]:
            msg = f"{section}: unknown axes {bad}; allowed: {AXES}"
            raise OptionError(msg)
        if self.interpolation not in {"bin", "linear"} or self.normalise not in {"none", "max"}:
            msg = f"{section}: interpolation must be bin or linear, normalise none or max"
            raise OptionError(msg)
        path = maps_dir / options["file"]
        if not path.is_file():
            msg = f"{section}: map not found: {path} (source: {options.get('source', 'not given')})"
            raise OptionError(msg)
        self.md5 = md5sum(path.resolve())
        if options.get("md5", self.md5) != self.md5:
            msg = f"{section}: {path} has md5 {self.md5}, the option file expects {options['md5']}"
            raise OptionError(msg)
        self.histogram = options["histogram"]
        with uproot.open(path) as f:
            if self.histogram not in f:
                msg = f"{section}: no histogram {self.histogram!r} in {path}"
                raise OptionError(msg)
            values, *edges = f[self.histogram].to_numpy()
        if values.ndim != len(self.axes):
            msg = f"{section}: {self.histogram} has {values.ndim} axes, the option file lists {len(self.axes)}"
            raise OptionError(msg)
        if not np.all(np.isfinite(values)):
            msg = f"{section}: {self.histogram} has non-finite bins"
            raise OptionError(msg)
        self.values = values / values.max() if self.normalise == "max" else values
        self.edges = edges

    def __call__(self, s_m, s_p, t, outside: str) -> np.ndarray:
        """Value at the points; beyond the axes 0 (outside="zero") or the outermost bin ("clamp")."""
        x = coordinates(self.axes, s_m, s_p, t)
        if self.interpolation == "linear":
            out = multilinear(self.values, [bin_centres(e) for e in self.edges], x)
        else:
            idx = [np.searchsorted(e, v, side="right") - 1 for e, v in zip(self.edges, x, strict=True)]
            out = self.values[tuple(np.clip(i, 0, len(e) - 2) for i, e in zip(idx, self.edges, strict=True))]
        if outside == "zero":
            inside = np.all([(v >= e[0]) & (v < e[-1]) for v, e in zip(x, self.edges, strict=True)], axis=0)
            out = np.where(inside, out, 0.0)
        return out

    def identity(self) -> dict:
        """What defines the map, independently of where the file is."""
        return {"md5": self.md5, "histogram": self.histogram, "axes": self.axes,
                "interpolation": self.interpolation, "normalise": self.normalise}


class ParametricModel:
    """Acceptance given by a formula of :mod:`kspipi.acceptance` (values in [0, 1])."""

    def __init__(self, section: str, options: dict, t_min: float, t_max: float) -> None:
        from kspipi.acceptance import Acceptance  # ruff: ignore[import-outside-top-level]

        _check_keys(section, options, {"model"}, {"model"})
        self.model = options["model"]
        if self.model not in MODELS:
            msg = f"{section}: model must be one of {MODELS}, not {self.model!r}"
            raise OptionError(msg)
        try:
            self.function = Acceptance(self.model, t_min, t_max)
        except ValueError as error:
            msg = f"{section}: {error}"
            raise OptionError(msg) from error

    def __call__(self, s_m, s_p, t, outside: str = "zero") -> np.ndarray:  # noqa: ARG002 (interface of Map)
        return self.function(s_m, s_p, t)

    def identity(self) -> dict:
        from aman_examples.parametric_acceptance import V4_PARAMETERS  # ruff: ignore[import-outside-top-level]

        return {"model": self.model, "parameters": {k: float(v) for k, v in V4_PARAMETERS.items()}}


def _fingerprint(content) -> str:
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:12]


def _chunked(function, s_m, s_p, t) -> np.ndarray:
    s_m, s_p, t = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (s_m, s_p, t))
    out = np.empty(len(t))
    for i in range(0, len(t), CHUNK):
        part = slice(i, i + CHUNK)
        out[part] = function(s_m[part], s_p[part], t[part])
    return out


class Effects:
    """Effects of one option file. Use :meth:`from_file` or, for sample metadata, :meth:`from_metadata`."""

    def __init__(self, options: dict) -> None:
        _check_keys("option file", options, TOP_KEYS, {"format", "name", "time_window"})
        if options["format"] != FORMAT:
            msg = f"option file: format {options['format']!r} is not supported (expected {FORMAT})"
            raise OptionError(msg)
        if options.get("frame", FRAME) != FRAME:
            msg = f"option file: frame must be {FRAME} (the only one implemented), not {options['frame']!r}"
            raise OptionError(msg)
        self.options = options
        self.name = str(options["name"])
        self.t_min, self.t_max = (float(v) for v in options["time_window"])
        if not 0 <= self.t_min < self.t_max:
            msg = f"option file: invalid time_window {options['time_window']}"
            raise OptionError(msg)
        maps_dir = Path(options.get("maps_dir", "."))
        self.factors = [
            ParametricModel(f"acceptance[{i}]", o, self.t_min, self.t_max) if isinstance(o, dict) and "model" in o
            else Map(f"acceptance[{i}]", o, maps_dir) for i, o in enumerate(options.get("acceptance") or [])]
        for i, m in enumerate(self.factors):
            if isinstance(m, Map) and (m.values.min() < 0 or m.values.max() > 1):
                msg = (f"acceptance[{i}]: values in [{m.values.min():.4g}, {m.values.max():.4g}], "
                       "expected [0, 1] (use normalise: max)")
                raise OptionError(msg)
        self.asymmetry_map, self.scale, self.sign = None, 0.0, "none"
        if asym := options.get("pipi_asymmetry"):
            _check_keys("pipi_asymmetry", asym, ASYMMETRY_KEYS, {"file", "histogram", "axes"})
            self.scale = float(asym.get("scale", 1.0))
            self.sign = asym.get("sign", "none")
            if self.sign not in {"none", "cos_theta"}:
                msg = "pipi_asymmetry: sign must be none or cos_theta"
                raise OptionError(msg)
            self.asymmetry_map = Map("pipi_asymmetry", {k: v for k, v in asym.items() if k in MAP_KEYS}, maps_dir)
            if self.max_asymmetry >= 1:
                msg = f"pipi_asymmetry: scale x map reaches {self.max_asymmetry:.3g}, it must stay below 1"
                raise OptionError(msg)

        self.secondary_fraction, self.extra_time = 0.0, 0.0
        if (secondaries := options.get("secondaries")) is not None:
            keys = {"fraction", "extra_time"}
            _check_keys("secondaries", secondaries, keys, keys)
            self.secondary_fraction, self.extra_time = (float(secondaries[k]) for k in ("fraction", "extra_time"))
            if not (0 <= self.secondary_fraction < 1 and 0 < self.extra_time < np.inf):
                msg = f"secondaries: fraction must be in [0, 1) and extra_time positive, not {secondaries}"
                raise OptionError(msg)

    def without_secondaries(self) -> Effects:
        """The same effects for prompt decays only (what the fit describes)."""
        return Effects({k: v for k, v in self.options.items() if k != "secondaries"})

    @classmethod
    def from_file(cls, path: str | Path) -> Effects:
        """Read an option file; maps_dir may use environment variables or be relative to the file."""
        import yaml  # ruff: ignore[import-outside-top-level]

        path = Path(path).expanduser().resolve()
        options = yaml.safe_load(path.read_text())
        if not isinstance(options, dict):
            msg = f"{path}: not an option file"
            raise OptionError(msg)
        maps_dir = os.path.expandvars(str(options.get("maps_dir", ".")))
        if "$" in maps_dir:
            msg = f"{path}: environment variable not set in maps_dir: {maps_dir}"
            raise OptionError(msg)
        return cls({**options, "maps_dir": str((path.parent / Path(maps_dir).expanduser()).resolve())})

    @classmethod
    def from_metadata(cls, meta: dict) -> Effects | None:
        """Effects a sample was generated with; None if it was not made from an option file."""
        return cls(meta["effects"]["options"]) if "effects" in meta else None

    @property
    def max_asymmetry(self) -> float:
        return 0.0 if self.asymmetry_map is None else abs(self.scale) * float(np.abs(self.asymmetry_map.values).max())

    @property
    def acceptance_id(self) -> str:
        """Same string = same acceptance (map contents, use and time window; not names or paths)."""
        return "effects:" + _fingerprint([[self.t_min, self.t_max], FRAME, [m.identity() for m in self.factors]])

    @property
    def asymmetry_id(self) -> str:
        if self.max_asymmetry == 0:
            return "none"
        return _fingerprint([self.asymmetry_map.identity(), self.sign, self.scale])

    def acceptance(self, s_m, s_p, t) -> np.ndarray:
        """eps(s, t) in [0, 1]; 0 outside the time window."""
        def product(s_m, s_p, t):
            inside = (t >= self.t_min) & (t < self.t_max)
            t = np.where(inside, t, self.t_min)
            out = inside.astype(float)
            for m in self.factors:
                out = out * m(s_m, s_p, t, outside="zero")
            return out
        return _chunked(product, s_m, s_p, t)

    __call__ = acceptance

    def asymmetry(self, s_m, s_p, t) -> np.ndarray:
        """q(s, t), scale included."""
        def q(s_m, s_p, t):
            if self.asymmetry_map is None:
                return np.zeros(len(t))
            out = self.scale * self.asymmetry_map(s_m, s_p, t, outside="clamp")
            return out * np.sign(pipi_variables(s_m, s_p)[1]) if self.sign == "cos_theta" else out
        return _chunked(q, s_m, s_p, t)

    def describe(self) -> dict:
        return {"acceptance": self.acceptance_id, "t_window": [self.t_min, self.t_max], "acceptance_majorant": 1.0,
                "effects": {"name": self.name, "asymmetry_id": self.asymmetry_id, "options": self.options}}
