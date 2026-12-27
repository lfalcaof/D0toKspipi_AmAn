"""Fit D0 -> KS pi+ pi- samples: time-integrated Dalitz fit and/or time-dependent mixing fit.

All seeds run in one process, so the normalisation caches (Gram matrix for the Dalitz
fit, amplitudes A and A_bar of the normalisation sample for the mixing fit) are built
once and reused. Normalisation paths may contain {seed} (one sample per seed).

AMP_PARS_MODE (--amp-pars-mode) sets how the amplitude couplings enter the mixing fit:
  fixed_true_couplings
      The couplings are fixed to the true values, those used to generate the toys (from
      the toy .json, else the model defaults). Only the mixing parameters float. Closure
      and acceptance tests; not possible on real data (the true couplings are unknown).
      A Dalitz fit, if run, is only reported: it does not feed the mixing fit.
  fit_couplings_and_mixing
      The couplings float together with the mixing parameters in the time-dependent fit
      (belle2018 only): what is done on real data. Start values from the time-integrated
      Dalitz fit if run (RUN_DALITZ_FIT=1), else the true couplings.

Never fix the couplings to the result of a time-integrated Dalitz fit of the same sample:
the time-integrated rate contains the mixing terms at first order, which such a fit
absorbs into the couplings (x, y pulled towards 0).

Outputs in --output-dir: config.json, summary_dalitz.csv, summary_mixing.csv,
seed<N>/fit_result.json, and seed<N>/fitted_sample.npy + projections.png if requested.

Usage: see run_campaign.sh (it builds the arguments from its settings).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent / "Generator"))
from kspipi.gpu import configure_from_environment  # noqa: E402

MIXING_PARAMETERS = ("x_mix", "y_mix", "qp_abs", "qp_phi")
DEFAULT_MIXING = {"x_mix": (0.0, -0.2, 0.2), "y_mix": (0.0, -0.05, 0.05),
                  "qp_abs": (1.0, 0.2, 2.0), "qp_phi": (0.0, -0.5, 0.5)}


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-template", required=True, help="sample path, with {seed}")
    p.add_argument("--seeds", default="1")
    p.add_argument("--norm-dalitz", default="", help="normalisation sample of the Dalitz fit")
    p.add_argument("--norm-mixing", default="", help="normalisation sample of the mixing fit")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model", default="belle2018")
    p.add_argument("--switches", default="")
    p.add_argument("--reference", default="auto")
    p.add_argument("--amp-pars-mode", choices=["fixed_true_couplings", "fit_couplings_and_mixing"],
                   default="fixed_true_couplings")
    p.add_argument("--run-dalitz", type=int, default=0)
    p.add_argument("--run-mixing", type=int, default=1)
    p.add_argument("--fitted-sample", type=int, default=0)
    p.add_argument("--nfit", type=int, default=100_000, help="Dalitz fit events (0 = all)")
    p.add_argument("--nnorm", type=int, default=10_000_000, help="Dalitz norm. events (0 = all)")
    p.add_argument("--nfit-mixing", type=int, default=100_000)
    p.add_argument("--nnorm-mixing", type=int, default=10_000_000)
    p.add_argument("--ntoys", type=int, default=1_000_000, help="fitted-sample events")
    p.add_argument("--mixing-float", default="x_mix,y_mix")
    p.add_argument("--mix-par", action="append", default=[],
                   help="name=init,low,high (x_mix, y_mix, qp_abs, qp_phi)")
    p.add_argument("--dalitz-limit", type=float, default=20.0, help="|Re|, |Im| limit of couplings")
    p.add_argument("--use-hesse", type=int, default=1)
    p.add_argument("--random-seed", type=int, default=12345, help="fitted-sample generation")
    p.add_argument("--pipi-weights", choices=["auto", "0", "1"], default="auto",
                   help="two-flavour toys: weight the normalisation by the pi pi flavour factor "
                        "(auto = when the option file has an asymmetry)")
    p.add_argument("--pipi-scale", type=float, default=1.0,
                   help="fraction f of the pi pi asymmetry known to the fit: normalisation weights "
                        "1 -/+ f q (1 = exact correction, 0 = none, > 1 = overcorrection)")
    p.add_argument("--effects", type=Path, default=None,
                   help="option file (kspipi.effects) with the pi pi asymmetry assumed by the fit "
                        "(default: that of the normalisation sample)")
    p.add_argument("--allow-mismatch", type=int, default=0,
                   help="1: do not stop when data and normalisation acceptances differ")
    return p


# --------------------------------------------------------------------------- helpers
def nmax(n: int) -> int | None:
    return None if n <= 0 else n


def acceptance_of(meta: dict) -> tuple[str, list[float]] | None:
    """(acceptance, t window) from the metadata of a sample."""
    if "acceptance" in meta:
        return meta["acceptance"], list(meta["t_window"])
    return None


def check_compatible(data_path: Path, norm_path: Path, allow: bool) -> None:
    from kspipi import samples  # ruff: ignore[import-outside-top-level]

    a, b = acceptance_of(samples.metadata(data_path)), acceptance_of(samples.metadata(norm_path))
    if a is None or b is None or a == b:
        return
    msg = f"Acceptance of the data {a} differs from the normalisation sample {b} ({norm_path})"
    if not allow:
        raise SystemExit(f"[ERROR] {msg}; set ALLOW_MISMATCH=1 to fit anyway")
    print(f"[WARNING] {msg}")


def fit_effects(args, data_meta: dict, norm_meta: dict):
    """Effects assumed by the fit: --effects, else those of the normalisation sample (None = no option file)."""
    from kspipi.effects import Effects  # ruff: ignore[import-outside-top-level]

    effects = Effects.from_file(args.effects) if args.effects else Effects.from_metadata(norm_meta)
    if effects is None:
        if "effects" in data_meta:
            raise SystemExit("[ERROR] toys made from an option file: give the one of the fit with --effects")
        return None
    norm_acceptance = acceptance_of(norm_meta)
    if norm_acceptance and norm_acceptance[0] != effects.acceptance_id:
        msg = f"The acceptance of --effects ({effects.name}) is not that of the normalisation sample {norm_acceptance}"
        if not args.allow_mismatch:
            raise SystemExit(f"[ERROR] {msg}; set ALLOW_MISMATCH=1 to fit anyway")
        print(f"[WARNING] {msg}; the acceptance of the fit is that of the sample")
    true_id = data_meta.get("effects", {}).get("asymmetry_id")
    if true_id is not None and true_id != effects.asymmetry_id:
        print("[WARNING] the pi pi asymmetry assumed by the fit differs from that of the toys")
    if data_meta.get("n_secondary"):
        print(f"[WARNING] {data_meta['n_secondary']} secondary decays in the toy: the fit treats them as prompt")
    return effects


def generator_couplings(meta: dict, model) -> dict[str, complex]:
    """Couplings of the generator if it used the same analytic model, else {}."""
    if meta.get("model") == "belle2018" and meta.get("active") == model.active:
        return {k: complex(*v) for k, v in meta.get("couplings", {}).items()}
    return {}


class NormCache:
    """Normalisation samples and their amplitude caches, reused across seeds."""

    def __init__(self) -> None:
        self.samples: dict = {}
        self.mixing: dict = {}
        self.basis: dict = {}
        self.gram: dict = {}
        self.pipi: dict = {}

    def sample(self, path: Path, n: int | None):
        from kspipi import samples  # ruff: ignore[import-outside-top-level]

        key = (str(path), n)
        if key not in self.samples:
            # keep at most the samples of the current seed (Dalitz and mixing): with one
            # normalisation sample per seed, memory would otherwise grow with the seeds
            if len(self.samples) >= 2:
                self.samples.pop(next(iter(self.samples)))
            self.samples[key] = samples.load(path, n)
            print(f"    normalisation sample {path}: {len(self.samples[key][2])} events")
        return self.samples[key]

    def mixing_amplitudes(self, model, path: Path, n: int | None, couplings: dict):
        """(A, A_bar, t) on the device; with fixed couplings also cached on disk."""
        import jax.numpy as jnp  # ruff: ignore[import-outside-top-level]

        s_m, s_p, t = self.sample(path, n)
        key = (str(path), n, model.key(), json.dumps({k: [v.real, v.imag] for k, v in sorted(couplings.items())}))
        if key in self.mixing:
            return self.mixing[key]
        a, a_bar = self._amplitudes_from_disk(model, path, s_m, s_p, couplings)
        result = (jnp.asarray(a), jnp.asarray(a_bar), jnp.asarray(t))
        self.mixing = {key: result}  # keep only the latest (device memory)
        return result

    def _amplitudes_from_disk(self, model, path, s_m, s_p, couplings):
        import hashlib  # ruff: ignore[import-outside-top-level]

        stat = Path(path).stat()
        tag = hashlib.sha256(json.dumps([model.key(), sorted((k, str(v)) for k, v in couplings.items()),
                                         len(s_m), stat.st_size, stat.st_mtime_ns]).encode()).hexdigest()[:12]
        cache = Path(path).with_suffix(f".amp_{tag}.npy")
        if cache.exists():
            stored = np.load(cache)
            print(f"    mixing cache: amplitudes read from {cache}")
            return stored[0], stored[1]
        start = time.time()
        a, a_bar = model.amplitudes(s_m, s_p, couplings)
        print(f"    mixing cache: amplitudes of {len(s_m)} events computed in {time.time() - start:.1f} s")
        try:
            np.save(cache, np.stack([a, a_bar]))
            print(f"    mixing cache: written to {cache}")
        except OSError as error:
            print(f"    mixing cache: not written ({error})")
        return a, a_bar

    def keep_basis(self, model, path: Path, n: int | None) -> None:
        """fit_couplings_and_mixing: keep the basis B, B_bar of the normalisation sample in memory."""
        if str(path) in self.basis and self.basis[str(path)][0] == n:
            return
        s_m, s_p, _ = self.sample(path, n)
        start = time.time()
        self.basis.clear()  # one basis in memory (K x N complex, twice)
        self.basis[str(path)] = (n, model.basis(s_m, s_p), model.basis(s_p, s_m))
        print(f"    mixing cache: basis of {len(s_m)} events computed in {time.time() - start:.1f} s")


def write_row(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [jsonable(v) for v in obj]
    if isinstance(obj, complex):
        return [obj.real, obj.imag]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def fit_both_flavours(args, model, cache, data_path, norm_path, meta, settings, couplings, n):
    """Samples with both flavours (column 4 = flav, metadata tag "both").

    Stored frame: D0bar events are CP conjugated (s+ <-> s-) and the acceptance is applied
    in that frame. They are fitted in the physical frame with tag D0bar: their amplitudes
    are (A_bar, A) of the stored point, and the normalisation sample is swapped in the
    same way (its (A, A_bar) columns exchanged), which reproduces the stored-frame
    acceptance. D0 and D0bar have their own normalisation (sum of two NLLs, shared
    mixing parameters and couplings). With --pipi-weights the normalisation is weighted
    by 1 -/+ f q(s, t) (option file, see fit_effects), the
    flavour factor of the toys for f = --pipi-scale = 1; f != 1 is an imperfect correction.
    """
    import mixing_fit  # ruff: ignore[import-outside-top-level]

    from kspipi import samples  # ruff: ignore[import-outside-top-level]

    full = np.load(data_path, mmap_mode="r")[:n]
    s_m, s_p, t, flav = (np.asarray(full[:, i], dtype=np.float64) for i in range(4))
    is_d0 = flav > 0
    norm_meta = samples.metadata(norm_path)
    effects = fit_effects(args, meta, norm_meta)
    has_asymmetry = effects is not None and effects.max_asymmetry > 0
    if args.pipi_weights == "1" and not has_asymmetry:
        raise SystemExit("[ERROR] PIPI_WEIGHTS=1, but the option file of the fit has no pi pi asymmetry")
    use_w = args.pipi_weights == "1" or (args.pipi_weights == "auto" and has_asymmetry)
    ns_m, ns_p, nt = cache.sample(norm_path, nmax(args.nnorm_mixing))
    q = None
    if use_w:
        key = (str(norm_path), len(nt), effects.asymmetry_id)
        if key not in cache.pipi:  # latest only
            cache.pipi = {key: effects.asymmetry(ns_m, ns_p, nt)}
        q = args.pipi_scale * cache.pipi[key]
    w_d0, w_d0bar = (None, None) if q is None else (1.0 - q, 1.0 + q)
    if args.amp_pars_mode == "fit_couplings_and_mixing":
        cache.keep_basis(model, norm_path, nmax(args.nnorm_mixing))
        _, nb, nb_bar = cache.basis[str(norm_path)]
        b, b_bar = model.basis(s_m, s_p), model.basis(s_p, s_m)
        parts = [
            {"tag": "D0", "data": (b[:, is_d0], b_bar[:, is_d0], t[is_d0]), "norm": (nb, nb_bar, nt), "w_norm": w_d0},
            {"tag": "D0bar", "data": (b_bar[:, ~is_d0], b[:, ~is_d0], t[~is_d0]), "norm": (nb_bar, nb, nt),
             "w_norm": w_d0bar},
        ]
        res = mixing_fit.fit_parts(parts, settings, model, couplings, args.dalitz_limit)
        res["couplings_used"] = "floated (start: generator / model default)"
    else:
        na, na_bar, nt_dev = cache.mixing_amplitudes(model, norm_path, nmax(args.nnorm_mixing), couplings)
        a, a_bar = model.amplitudes(s_m, s_p, couplings)
        parts = [
            {"tag": "D0", "data": (a[is_d0], a_bar[is_d0], t[is_d0]), "norm": (na, na_bar, nt_dev), "w_norm": w_d0},
            {"tag": "D0bar", "data": (a_bar[~is_d0], a[~is_d0], t[~is_d0]), "norm": (na_bar, na, nt_dev),
             "w_norm": w_d0bar},
        ]
        res = mixing_fit.fit_parts(parts, settings)
        res["couplings_used"] = "model default"
    res["pipi_weights"] = bool(use_w)
    res["pipi_scale"] = args.pipi_scale if use_w else 0.0
    res["effects"] = effects.describe()["effects"] if effects else None
    return res


# --------------------------------------------------------------------------- main
def main() -> None:  # ruff: ignore[too-many-locals, too-many-statements, too-many-branches]
    args = make_parser().parse_args()
    configure_from_environment()
    import dalitz_fit  # ruff: ignore[import-outside-top-level]
    import mixing_fit  # ruff: ignore[import-outside-top-level]
    from generate import parse_seeds  # ruff: ignore[import-outside-top-level]

    from kspipi import samples  # ruff: ignore[import-outside-top-level]
    from kspipi.gpu import describe  # ruff: ignore[import-outside-top-level]
    from kspipi.models import AmplitudeModel, parse_switches  # ruff: ignore[import-outside-top-level]

    if args.amp_pars_mode == "fit_couplings_and_mixing" and args.model != "belle2018":
        raise SystemExit("[ERROR] AMP_PARS_MODE=fit_couplings_and_mixing needs AMPLITUDE_MODEL=belle2018")
    if args.run_dalitz and args.model != "belle2018":
        raise SystemExit("[ERROR] The Dalitz fit needs AMPLITUDE_MODEL=belle2018 (belle_cache has no couplings)")
    mixing_pars = dict(DEFAULT_MIXING)
    for item in args.mix_par:
        name, _, values = item.partition("=")
        if name not in MIXING_PARAMETERS:
            raise SystemExit(f"[ERROR] unknown mixing parameter {name}")
        mixing_pars[name] = tuple(float(v) for v in values.split(","))
    floating = [p for p in args.mixing_float.replace(" ", "").split(",") if p]
    if set(floating) - set(MIXING_PARAMETERS):
        raise SystemExit(f"[ERROR] MIXING_FLOAT_PARAMS must be among {MIXING_PARAMETERS}")
    settings = mixing_fit.MixingSettings(
        floating, {k: v[0] for k, v in mixing_pars.items()},
        {k: (v[1], v[2]) for k, v in mixing_pars.items()}, bool(args.use_hesse))

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    config = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "mixing_parameters": mixing_pars, "backend": describe(),
              "git_commit": samples.git_commit(), "host": os.uname().nodename}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"[fit] {describe()}")

    model = AmplitudeModel(args.model, parse_switches(args.switches), args.reference)
    cache = NormCache()
    for seed in parse_seeds(args.seeds):
        start_seed = time.time()
        data_path = Path(args.data_template.format(seed=seed))
        meta = samples.metadata(data_path)
        truth = samples.truth(data_path)
        tag = truth.get("tag", "D0")
        n_load = max(args.nfit, args.nfit_mixing) if min(args.nfit, args.nfit_mixing) > 0 else None
        s_m, s_p, t = samples.load(data_path, n_load)
        seed_dir = out / f"seed{seed}"
        seed_dir.mkdir(exist_ok=True)
        record: dict = {"seed": seed, "data": str(data_path), "tag": tag, "truth": truth}
        print(f"=== seed {seed}: {data_path} ({len(t)} events loaded, tag {tag})")
        gen_couplings = generator_couplings(meta, model) if model.name == "belle2018" else {}
        mixing_couplings = dict(gen_couplings)

        # ------------------------------------------------------------ Dalitz fit
        if args.run_dalitz:
            norm_path = Path(args.norm_dalitz.format(seed=seed))
            check_compatible(data_path, norm_path, args.allow_mismatch)
            ns_m, ns_p, _ = cache.sample(norm_path, nmax(args.nnorm))
            gkey = (str(norm_path), nmax(args.nnorm))
            if gkey not in cache.gram:
                cache.gram = {gkey: dalitz_fit.gram_matrix(model, norm_path, ns_m, ns_p)}
            n = nmax(args.nfit)
            basis = model.basis(s_m[:n], s_p[:n])
            res = dalitz_fit.fit(model, basis, cache.gram[gkey], limit=args.dalitz_limit,
                                 use_hesse=bool(args.use_hesse))
            true = {**model.default_couplings, **gen_couplings}
            row = {"seed": seed, "valid": res["valid"], "edm": res["edm"], "nll": res["nll"],
                   "n_data": res["n_data"], "n_norm": len(ns_m), "calls": res["calls"]}
            for name in dalitz_fit.parameter_names(model):
                comp, part = name.rsplit("_", 1)
                value, error = res["values"][name], res["errors"][name]
                tv = getattr(true[comp], "real" if part == "re" else "imag")
                row.update({name: value, f"{name}_err": error, f"{name}_true": tv,
                            f"{name}_pull": (value - tv) / error if error > 0 else float("nan")})
            row["time_s"] = res["time_s"]
            write_row(out / "summary_dalitz.csv", row)
            record["dalitz"] = res
            print(f"    Dalitz fit: valid {res['valid']}, NLL {res['nll']:.3f}, "
                  f"{res['calls']} calls, {res['time_s']:.1f} s")
            if args.amp_pars_mode == "fit_couplings_and_mixing":
                # start values only: the couplings float again in the mixing fit
                mixing_couplings = {k: complex(*v) for k, v in res["couplings"].items()}

        # ------------------------------------------------------------ mixing fit
        if args.run_mixing:
            norm_path = Path(args.norm_mixing.format(seed=seed))
            check_compatible(data_path, norm_path, args.allow_mismatch)
            n = nmax(args.nfit_mixing)
            if tag == "both":
                res = fit_both_flavours(args, model, cache, data_path, norm_path, meta, settings,
                                        mixing_couplings, n)
                if args.amp_pars_mode == "fit_couplings_and_mixing":
                    mixing_couplings = {k: complex(*v) for k, v in res["couplings"].items()}
            elif args.amp_pars_mode == "fit_couplings_and_mixing":
                cache.keep_basis(model, norm_path, nmax(args.nnorm_mixing))
                _, nb, nb_bar = cache.basis[str(norm_path)]
                _, _, nt = cache.sample(norm_path, nmax(args.nnorm_mixing))
                data_basis = (model.basis(s_m[:n], s_p[:n]), model.basis(s_p[:n], s_m[:n]), t[:n])
                res = mixing_fit.fit_couplings_and_mixing(model, data_basis, (nb, nb_bar, nt), tag, settings,
                                                  mixing_couplings, args.dalitz_limit)
                res["couplings_used"] = "floated (start: " + (
                    "Dalitz fit)" if args.run_dalitz else "generator)")
                mixing_couplings = {k: complex(*v) for k, v in res["couplings"].items()}
                true = {**model.default_couplings, **gen_couplings}
                write_row(out / "summary_couplings.csv", {
                    "seed": seed, "valid": res["valid"],
                    **{f"{c}_{part}{suffix}": val for c, (re_, im_) in res["couplings"].items()
                       for part, val0, err0, tv in (
                           ("re", re_, res["coupling_errors"][c][0], true[c].real),
                           ("im", im_, res["coupling_errors"][c][1], true[c].imag))
                       for suffix, val in (("", val0), ("_err", err0), ("_true", tv),
                                           ("_pull", (val0 - tv) / err0 if err0 > 0 else float("nan")))}})
            else:
                norm = cache.mixing_amplitudes(model, norm_path, nmax(args.nnorm_mixing), mixing_couplings)
                a, a_bar = model.amplitudes(s_m[:n], s_p[:n], mixing_couplings)
                res = mixing_fit.fit((a, a_bar, t[:n]), norm, tag, settings)
                res["couplings_used"] = "generator" if gen_couplings else "model default"
            row = {"seed": seed, "tag": tag, "valid": res["valid"], "accurate": res["accurate"],
                   "edm": res["edm"], "nll": res["nll"], "n_data": res["n_data"],
                   "n_norm": res["n_norm"], "calls": res["calls"], "at_limit": res["at_limit"]}
            for p in MIXING_PARAMETERS:
                value, error = res["values"][p], res["errors"][p]
                row[p], row[f"{p}_err"] = value, error
                if p in truth:
                    row[f"{p}_true"] = truth[p]
                    row[f"{p}_pull"] = (value - truth[p]) / error if error > 0 else float("nan")
            row["corr_xy"] = res.get("corr_xy", float("nan"))
            row["time_s"] = res["time_s"]
            write_row(out / "summary_mixing.csv", row)
            record["mixing"] = res
            msg = ", ".join(f"{p} = {res['values'][p]:+.6f} +- {res['errors'][p]:.6f}" for p in floating)
            print(f"    mixing fit: valid {res['valid']}, {msg}, {res['calls']} calls, {res['time_s']:.1f} s")

        # ------------------------------------------------------------ fitted sample
        if args.fitted_sample:
            import fitted_sample  # ruff: ignore[import-outside-top-level]

            fitted_sample.create(record, model, meta, args, seed_dir, (s_m, s_p, t),
                                 mixing_couplings)
        record["time_s"] = time.time() - start_seed
        (seed_dir / "fit_result.json").write_text(json.dumps(jsonable(record), indent=2))
        # free the device arrays of this seed (iminuit keeps them in reference cycles):
        # without this fit_couplings_and_mixing runs out of GPU memory after a few seeds
        res = None
        gc.collect()
    print(f"[fit] done: {out}")


if __name__ == "__main__":
    main()
