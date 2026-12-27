# D0 → KS π+ π− toys

[![BSD 3-Clause license](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)

Generate toys of D0 → KS π+ π− with charm mixing and CP violation, add the experimental effects you
choose, and fit x, y, |q/p| and φ with a time-dependent amplitude fit.

**Documentation:** <https://lfalcaof.github.io/D0toKspipi_AmAn>

## Quick start

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/lfalcaof/D0toKspipi_AmAn.git
cd D0toKspipi_AmAn
uv sync     # add --extra cuda for NVIDIA GPUs (Linux)
CAMPAIGN=first SEED_END=2 NEVENTS_TOY=50000 NEVENTS_NORM=500000 ./run_campaign.sh
```

This generates two small toys with the default effects and fits them; the results are in
`output/first/fits/`.

## Effects

The effects are chosen with an option file: `EFFECTS=options/<file>.yaml ./run_campaign.sh`.
[`options/README.md`](options/README.md) lists the files and all keys, and shows how to use your own maps.

| Effect | |
|---|---|
| Acceptance in the Dalitz plot and decay time, with correlations | available |
| π+π− detection asymmetry | available |
| Secondary decays (D from b hadrons) | in the toys; not modelled by the fit |
| Decay-time resolution, phase-space resolution | not yet |

The normalisation sample and the fit can be given different effects from the toys, to measure the bias
of an imperfect correction.

## Content

| | |
|---|---|
| `run_campaign.sh` | launcher: toys, normalisation samples and fits |
| `options/`, `inputs/` | option files and default maps |
| `examples/` | option file with invented maps |
| `Generator/`, `Fitter/`, `src/kspipi/` | generator, fit and shared code |
| `src/aman_examples/` | amplitude model, mixing, phase space, parametric acceptance, bin-flip ratios |
| `docs/` | documentation and notebooks |
| `tests/` | `uv run pytest -n auto` |

## Origin and licence

`src/aman_examples`, its tests and the notebooks come from Maurizio Martinelli's
[aman-examples](https://github.com/cpviolation/aman-examples) (commit `9c40613`). BSD 3-Clause, see
[`LICENSE`](LICENSE).
