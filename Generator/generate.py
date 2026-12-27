"""Generate D0 -> KS pi+ pi- toys (signal) or normalisation samples (norm).

signal: events distributed as  I_rel(A, A_bar, t; x, y, q/p, tag) x exp(-t) x eps(s, t)
norm:   events distributed as  exp(-t) x eps(s, t)       (uniform in the Dalitz plot)
with t/tau in [t_min, t_max), eps the acceptance of kspipi.acceptance (``none`` = 1).
A normalisation sample with the same acceptance as the data gives the likelihood
normalisation as a plain mean of the rate (the acceptance is never needed in the fit).

Accept-reject with fixed majorants, in two independent steps:
  1. keep with probability eps (<= 1 by construction; exact, no majorant needed);
  2. keep with probability I_rel / M_I, M_I = SAFETY x the largest I_rel of a pilot
     sample. Every batch is checked: if an event has I_rel > M_I, the sample is restarted
     with a larger M_I (all kept events always share the same majorant).
With --effects <option file> (kspipi.effects) the acceptance, the time window and the pi pi
asymmetry come from the file. --tag both then gives a two-flavour toy with exactly --nevents
events, D0 / D0bar split 50/50 (binomial), D0bar stored CP-conjugated (s+ <-> s-), and the
columns flav (+1 / -1) and pipi_asymm (flav x q) added. The asymmetry enters step 1 as
eps (1 - flav q) / (1 + max|q|). It is not applied to a normalisation sample: the fit
weights the sample, once per flavour.
Secondaries of the option file (signal, --tag both): each flavour gets a binomial number of
them. The D decay time is drawn from exp(-t_D) in [0, t_max) and gives the rate; the stored
time t = t_D + u, u exponential, gives eps, q and the window. Columns secondary (0 / 1) and
t_true (= t_D) are added.

Random numbers: numpy PCG64 from SeedSequence([seed, stream]), stream 0 for signal and
1 for norm (two-flavour toys: [seed, 0, 0] split and order, [seed, 0, 1] D0,
[seed, 0, 2] D0bar; secondaries: [seed, 0, 3] and [seed, 0, 4] the same, [seed, 0, 5] their
number), so a toy and a normalisation sample never share random numbers.

Output per seed: <outdir>/<name>.npy (columns m2(KS pi-), m2(KS pi+), t/tau) and
<name>.json (settings, truth, majorants, counts, git commit).

Usage (see run_campaign.sh):
  python Generator/generate.py --sample signal --seeds 1-10 --nevents 1000000 \\
      --acceptance sbi --x 0.004 --y 0.0065 --outdir output/MyCampaign/toys
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kspipi.gpu import configure_from_environment  # noqa: E402

STREAMS = {"signal": 0, "norm": 1}


def parse_seeds(text: str) -> list[int]:
    """'1-5,8,10-12' -> [1, 2, 3, 4, 5, 8, 10, 11, 12]."""
    seeds: list[int] = []
    for part in text.replace(" ", "").split(","):
        if "-" in part:
            lo, hi = part.split("-")
            seeds += list(range(int(lo), int(hi) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sample", choices=list(STREAMS), default="signal")
    p.add_argument("--seeds", default="1", help="e.g. 1-100 or 1,5,7")
    p.add_argument("--nevents", type=int, default=100_000, help="events kept per sample")
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--name", default=None, help="file name template with {seed} "
                   "(default toy_seed{seed} for signal, norm_seed{seed} for norm)")
    p.add_argument("--model", default="belle2018", help="belle2018 | belle_cache")
    p.add_argument("--switches", default="", help="component switches, e.g. omega=0,rho1450=0")
    p.add_argument("--couplings", default="", help="JSON (or file) {component: [re, im]}")
    p.add_argument("--x", type=float, default=0.0)
    p.add_argument("--y", type=float, default=0.0)
    p.add_argument("--qop", type=float, default=1.0, help="|q/p|")
    p.add_argument("--qop-phase", type=float, default=0.0, help="arg(q/p) [rad]")
    p.add_argument("--tag", choices=["D0", "D0bar", "both"], default="D0",
                   help="flavour at production (both: needs --effects)")
    p.add_argument("--acceptance", default="none", help="none | sbi | factorised (single-flavour toys without option file)")
    p.add_argument("--effects", type=Path, default=None,
                   help="option file (YAML) with the effects; replaces --acceptance, --tmin and --tmax")
    p.add_argument("--tmin", type=float, default=0.5)
    p.add_argument("--tmax", type=float, default=8.0)
    p.add_argument("--batch", type=int, default=2_000_000, help="domain events per batch")
    p.add_argument("--pilot", type=int, default=4_000_000, help="pilot events for M_I")
    p.add_argument("--safety", type=float, default=1.2, help="M_I = safety x pilot maximum")
    p.add_argument("--overwrite", action="store_true")
    return p


class Generator:
    def __init__(self, args: argparse.Namespace) -> None:
        from kspipi.acceptance import Acceptance  # ruff: ignore[import-outside-top-level]
        from kspipi.models import AmplitudeModel, parse_couplings, parse_switches  # ruff: ignore[import-outside-top-level]
        from kspipi.phasespace import DomainSampler  # ruff: ignore[import-outside-top-level]

        self.args = args
        self.effects = None
        if args.effects:
            from kspipi.effects import Effects  # ruff: ignore[import-outside-top-level]

            if args.acceptance != "none":
                raise SystemExit("[ERROR] use either --acceptance or --effects")
            # an option file, or effects already loaded (fitted sample)
            loaded = isinstance(args.effects, Effects)
            self.effects = self.acceptance = args.effects if loaded else Effects.from_file(args.effects)
            args.tmin, args.tmax = self.effects.t_min, self.effects.t_max
            if args.sample == "signal" and args.tag == "D0bar":
                raise SystemExit("[ERROR] with an option file use --tag both or D0 (D0bar is stored CP-conjugated)")
            if args.sample == "signal" and args.tag != "both" and self.effects.max_asymmetry > 0:
                raise SystemExit("[ERROR] a pi pi asymmetry needs --tag both")
            if args.sample == "signal" and args.tag != "both" and self.effects.secondary_fraction > 0:
                raise SystemExit("[ERROR] secondaries need --tag both")
        else:
            if args.tag == "both":
                raise SystemExit("[ERROR] --tag both needs --effects")
            self.acceptance = Acceptance(args.acceptance, args.tmin, args.tmax)
        self.model = None
        if args.sample == "signal":
            self.model = AmplitudeModel(args.model, parse_switches(args.switches),
                                        couplings=parse_couplings(args.couplings))
            masses = self.model.masses
        else:
            from aman_examples.acceptance import DEFAULT_MASSES  # ruff: ignore[import-outside-top-level]

            m_pi, m_ks, m_d = DEFAULT_MASSES
            masses = (m_pi, m_ks, m_pi, m_d)
        self.domain = DomainSampler(masses, args.tmin, args.tmax)
        self.domain_secondary = DomainSampler(masses, 0.0, args.tmax)  # t_D: before the b-hadron flight is added

    def rate(self, s_m, s_p, t, tag: str):
        """Rate at the stored point (D0bar of a two-flavour toy: CP-conjugated, A <-> A_bar)."""
        from kspipi.rate import rate_numpy  # ruff: ignore[import-outside-top-level]

        a = self.args
        amp, amp_bar = self.model.amplitudes(s_m, s_p)
        if a.tag == "both" and tag == "D0bar":
            amp, amp_bar = amp_bar, amp
        return rate_numpy(amp, amp_bar, t, a.x, a.y, a.qop, a.qop_phase, tag=tag)

    def detection(self, s_m, s_p, t, tag: str):
        """Probability of step 1: eps, times the flavour factor for a two-flavour toy."""
        eps = self.acceptance(s_m, s_p, t)
        if self.args.tag != "both" or self.effects.max_asymmetry == 0:
            return eps
        flav = 1.0 if tag == "D0" else -1.0
        return eps * (1.0 - flav * self.effects.asymmetry(s_m, s_p, t)) / (1.0 + self.effects.max_asymmetry)

    def pilot_majorant(self, rng, tag: str, secondary: bool) -> float:
        s_m, s_p, t = (self.domain_secondary if secondary else self.domain)(self.args.pilot, rng)
        return self.args.safety * float(self.rate(s_m, s_p, t, tag).max())

    def generate(self, seed: int) -> tuple[np.ndarray, dict]:
        a = self.args
        if a.sample == "norm" or a.tag != "both":
            return self.generate_one(seed, [seed, STREAMS[a.sample]], a.nevents, a.tag)
        rng = np.random.default_rng([seed, STREAMS["signal"], 0])
        n_d0 = int(rng.binomial(a.nevents, 0.5))
        parts, metas = [], {}
        columns = ["m2KsPiMinus", "m2KsPiPlus", "t_over_tau", "flav", "pipi_asymm"]
        samples = [(1.0, "D0", n_d0, 1, False), (-1.0, "D0bar", a.nevents - n_d0, 2, False)]
        if fraction := self.effects.secondary_fraction:
            columns += ["secondary", "t_true"]
            n_sec = np.random.default_rng([seed, STREAMS["signal"], 5]).binomial([n_d0, a.nevents - n_d0], fraction)
            samples = [(f, tag, n - int(k), s, False) for (f, tag, n, s, _), k in zip(samples, n_sec, strict=True)] + [
                (f, tag, int(k), s + 2, True) for (f, tag, _, s, _), k in zip(samples, n_sec, strict=True) if k]
        for flav, tag, n, stream, secondary in samples:
            key = f"{tag}_secondary" if secondary else tag
            data, metas[key] = self.generate_one(seed, [seed, STREAMS["signal"], stream], n, tag, secondary)
            q = flav * self.effects.asymmetry(data[:, 0], data[:, 1], data[:, 2])
            part = [data[:, :3], np.full(n, flav), q]
            if fraction:
                part += [np.full(n, float(secondary)), data[:, 3] if secondary else data[:, 2]]
            parts.append(np.column_stack(part))
        data = np.concatenate(parts)
        common = {k: v for k, v in metas["D0"].items() if all(m[k] == v for m in metas.values())}
        meta = {**common, "columns": columns, "tag": "both", "n_kept": a.nevents, "n_d0": n_d0,
                "acceptance_efficiency": sum(m["n_after_acceptance"] for m in metas.values())
                / sum(m["n_domain_generated"] for m in metas.values()),
                "majorant_restarts": sum(m["majorant_restarts"] for m in metas.values()),
                **({"n_secondary": sum(k for *_, k, _, sec in samples if sec)} if fraction else {}),
                "generation": {t: {k: v for k, v in m.items() if k not in common} for t, m in metas.items()}}
        return data[rng.permutation(len(data))], meta

    def generate_one(self, seed: int, seed_sequence: list[int], n_events: int, tag: str,
                     secondary: bool = False) -> tuple[np.ndarray, dict]:
        """Events (s-, s+, t) of one flavour; for secondaries also a fourth column, the D decay time."""
        a = self.args
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed_sequence)))
        m_rate = self.pilot_majorant(rng, tag, secondary) if a.sample == "signal" else None
        restarts = 0
        accept = self.acceptance if a.sample == "norm" else lambda *p: self.detection(*p, tag)
        while True:
            kept, n_domain, n_after_acc, restart = [], 0, 0, False
            n_kept = 0
            while n_kept < n_events:
                s_m, s_p, t = (self.domain_secondary if secondary else self.domain)(a.batch, rng)
                t_true = t
                if secondary:
                    t = t + rng.exponential(self.effects.extra_time, a.batch)
                n_domain += a.batch
                keep = rng.uniform(size=a.batch) < accept(s_m, s_p, t)
                s_m, s_p, t, t_true = s_m[keep], s_p[keep], t[keep], t_true[keep]
                n_after_acc += int(keep.sum())
                if m_rate is not None and len(t):
                    w = self.rate(s_m, s_p, t_true, tag)
                    if w.max() > m_rate:
                        m_rate = a.safety * float(w.max())
                        restarts += 1
                        restart = True
                        print(f"    seed {seed}: rate above the majorant, restarting with M_I = {m_rate:.6g}")
                        break
                    keep = rng.uniform(size=len(t)) * m_rate < w
                    s_m, s_p, t, t_true = s_m[keep], s_p[keep], t[keep], t_true[keep]
                kept.append(np.column_stack([s_m, s_p, t, t_true] if secondary else [s_m, s_p, t]))
                n_kept += len(t)
            if not restart:
                break
        data = np.concatenate(kept)[:n_events]
        meta = {
            "generator": "Generator/generate.py", "sample": a.sample, "seed": seed,
            "seed_sequence": seed_sequence, "n_kept": int(len(data)),
            "n_domain_generated": n_domain, "n_after_acceptance": n_after_acc,
            "acceptance_efficiency": n_after_acc / n_domain,
            "rate_majorant": m_rate, "majorant_restarts": restarts,
            "pilot_events": a.pilot if a.sample == "signal" else 0, "safety": a.safety,
            **self.acceptance.describe(),
        }
        if a.sample == "signal":
            meta.update({"x": a.x, "y": a.y, "qop": a.qop, "qop_phase": a.qop_phase,
                         "tag": tag, **self.model.describe()})
        else:
            meta.update({"amplitude": "flat"})
        return data, meta


def main() -> None:
    args = make_parser().parse_args()
    configure_from_environment()
    from kspipi.gpu import describe  # ruff: ignore[import-outside-top-level]
    from kspipi.samples import save  # ruff: ignore[import-outside-top-level]

    name = args.name or ("toy_seed{seed}" if args.sample == "signal" else "norm_seed{seed}")
    print(f"[generate] {describe()}")
    print(f"[generate] {vars(args)}")
    gen = Generator(args)
    for seed in parse_seeds(args.seeds):
        path = args.outdir / name.format(seed=seed)
        if path.with_suffix(".npy").exists() and not args.overwrite:
            print(f"  seed {seed}: {path}.npy exists, skipped (use --overwrite)")
            continue
        start = time.time()
        data, meta = gen.generate(seed)
        meta["time_s"] = time.time() - start
        meta["host"] = os.uname().nodename
        save(path, data, meta)
        print(f"  seed {seed}: {len(data)} events -> {path}.npy  ({meta['time_s']:.1f} s, "
              f"acc. eff. {meta['acceptance_efficiency']:.4f}, restarts {meta['majorant_restarts']})")


if __name__ == "__main__":
    main()
