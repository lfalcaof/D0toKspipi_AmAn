"""Fitted sample: events generated from the fitted model, and projections data vs fit.

Couplings: from the Dalitz fit if it ran, otherwise those used in the mixing fit.
Mixing parameters: from the mixing fit if it ran, otherwise the truth of the toy (or 0).
Acceptance and decay-time window: those of the data sample (from its .json); no secondaries.
Output in seed<N>/: fitted_sample.npy/.json and projections.png.
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def create(record: dict, model, meta: dict, args, seed_dir, data, mixing_couplings: dict) -> None:
    import matplotlib  # ruff: ignore[import-outside-top-level]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]
    from generate import Generator  # ruff: ignore[import-outside-top-level]
    from run_fit import acceptance_of  # ruff: ignore[import-outside-top-level]

    from kspipi.effects import Effects  # ruff: ignore[import-outside-top-level]
    from kspipi.samples import save  # ruff: ignore[import-outside-top-level]

    if "dalitz" in record:
        couplings = {k: complex(*v) for k, v in record["dalitz"]["couplings"].items()}
    else:
        couplings = mixing_couplings
    truth = record["truth"]
    values = record["mixing"]["values"] if "mixing" in record else {
        k: truth.get(k, d) for k, d in (("x_mix", 0.0), ("y_mix", 0.0), ("qp_abs", 1.0), ("qp_phi", 0.0))}
    acc = acceptance_of(meta) or ("none", [0.5, 8.0])
    effects = Effects.from_metadata(meta)
    if effects:
        effects = effects.without_secondaries()  # not described by the fit
    switches = ",".join(f"{c}={int(on)}" for c, on in model.switches.items())
    gen_args = argparse.Namespace(
        sample="signal", nevents=args.ntoys, model=model.name, switches=switches,
        couplings=json.dumps({k: [v.real, v.imag] for k, v in couplings.items()}),
        x=values["x_mix"], y=values["y_mix"], qop=values["qp_abs"], qop_phase=values["qp_phi"],
        tag=record["tag"], acceptance="none" if effects else acc[0], effects=effects, tmin=acc[1][0], tmax=acc[1][1],
        batch=2_000_000, pilot=4_000_000, safety=1.2)
    sample, info = Generator(gen_args).generate(args.random_seed + record["seed"])
    info["purpose"] = "fitted sample"
    save(seed_dir / "fitted_sample", sample, info)

    msq = sum(m**2 for m in model.masses)
    variables = [
        (r"$m^2(K^0_S\pi^-)$ [GeV$^2$]", data[0], sample[:, 0]),
        (r"$m^2(K^0_S\pi^+)$ [GeV$^2$]", data[1], sample[:, 1]),
        (r"$m^2(\pi^+\pi^-)$ [GeV$^2$]", msq - data[0] - data[1], msq - sample[:, 0] - sample[:, 1]),
        (r"$t/\tau$", data[2], sample[:, 2]),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(17, 6), sharex="col",
                             gridspec_kw={"height_ratios": [3, 1]}, tight_layout=True)
    for i, (label, d, f) in enumerate(variables):
        edges = np.linspace(min(d.min(), f.min()), max(d.max(), f.max()), 101)
        nd, _ = np.histogram(d, edges)
        nf, _ = np.histogram(f, edges)
        scale = nd.sum() / nf.sum()
        centers = 0.5 * (edges[1:] + edges[:-1])
        axes[0, i].errorbar(centers, nd, np.sqrt(nd), fmt=".", color="black", label="data")
        axes[0, i].step(centers, nf * scale, where="mid", color="C0", label="fit")
        if i == 3:  # ruff: ignore[magic-value-comparison]
            axes[0, i].set_yscale("log")
        sigma = np.sqrt(nd + scale**2 * nf)
        pull = np.where(sigma > 0, (nd - scale * nf) / np.where(sigma > 0, sigma, 1), 0)
        axes[1, i].bar(centers, pull, width=edges[1] - edges[0], color="gray")
        axes[1, i].axhline(0, color="black", lw=0.5)
        axes[1, i].set_ylim(-5, 5)
        axes[1, i].set_xlabel(label)
    axes[0, 0].legend()
    axes[1, 0].set_ylabel("pull")
    fig.suptitle(f"seed {record['seed']}: data ({len(data[2])}) vs fitted sample ({len(sample)})")
    fig.savefig(seed_dir / "projections.png", dpi=110)
    plt.close(fig)
    print(f"    fitted sample: {len(sample)} events, {seed_dir / 'projections.png'}")
