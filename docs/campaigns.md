# Settings of `run_campaign.sh`

`run_campaign.sh` generates toys and normalisation samples and fits them. Every setting is a variable
of the script, set in the environment or in a copy of the file.

| Setting | Meaning |
|---|---|
| `MODE` | `generate`, `fit`, `generate+fit`, or `norm` (normalisation samples only) |
| `CAMPAIGN` | folder `output/<CAMPAIGN>/` with `toys/`, `norm/`, `fits/<RUN_TAG>/`, `logs/` |
| `SEED_START`, `SEED_END` / `SEED_LIST` | toys to generate/fit (`SEED_LIST="1,4,7-9"`) |
| `USE_GPU`, `GPU_ID`, `GPU_MEMORY_GROWTH` | GPU (1) or CPU (0); memory on demand |
| `AMPLITUDE_MODEL` / `GEN_AMPLITUDE_MODEL` | `belle2018` (analytic) or `belle_cache` (binned) for the fit / the toys |
| `A1_RHO770` … `A15_PIPI_SWAVE_KMATRIX` | resonance switches (`belle2018`) |
| `X_TRUE`, `Y_TRUE`, `QOP_TRUE`, `QOP_PHASE_TRUE`, `TAG` | truth of the toys, flavour at production (`D0`/`D0bar`) |
| `EFFECTS`, `NORM_EFFECTS`, `FIT_EFFECTS` | option files (YAML) of the toys / the normalisation sample / the fit, see {doc}`effects`; both flavours generated. Default `options/run2_block8_LL.yaml`; `EFFECTS=none` uses the next row, with one flavour |
| `ACCEPTANCE`, `TIME_MIN`, `TIME_MAX` | `none`, `sbi` (fitted v4 acceptance) or `factorised` (ε_DP(s) ε_t(t) from v4, `src/kspipi/factorised.py`); t/τ window |
| `NEVENTS_TOY`, `NEVENTS_NORM`, `NORM_SEED`, `GENERATE_NORM` | events per toy; normalisation sample |
| `NORM_SEEDS`, `NORM_DIR`, `NORM_ACCEPTANCE` | one normalisation sample per seed (`NORM_SEEDS="${SEEDS}"`, files `norm_seed<N>.npy` in `NORM_DIR`), its acceptance (default `ACCEPTANCE`); fit a different acceptance with `ALLOW_MISMATCH=1` |
| `DATA_TEMPLATE`, `INTEGRATION_PATH_DALITZ`, `INTEGRATION_PATH_MIXING` | inputs of the fit (default: this campaign); may contain `{seed}` |
| `RUN_DALITZ_FIT`, `RUN_MIXING_FIT`, `CREATE_FITTED_SAMPLE` | fit stages (0/1) |
| `AMP_PARS_MODE` | couplings in the mixing fit: `fixed_true_couplings` (fixed to the generator values; closure/acceptance tests) or `fit_couplings_and_mixing` (floated together with x, y, as on real data; start values from the Dalitz fit if `RUN_DALITZ_FIT=1`). Never fix the couplings to a time-integrated Dalitz fit of the same sample: it absorbs the mixing |
| `REFERENCE_COMPONENT` | fixed coupling of the Dalitz fit (`auto` = ρ(770)) |
| `MIXING_FLOAT_PARAMS` | among `x_mix,y_mix,qp_abs,qp_phi` |
| `X_MIX_INIT/LOW/HIGH`, … `QP_PHI_…` | minimiser start values and bounds (not the truth) |
| `NFIT`, `NNORM`, `NFIT_MIXING`, `NNORM_MIXING`, `NTOYS` | events used (0 = all) and fitted-sample size |
| `RUN_TAG`, `OUTPUT_DIR`, `RANDOM_SEED` | output of the fit |

The script prints a summary, checks that every input exists, refuses to overwrite an
existing `fits/<RUN_TAG>` and copies itself next to the results.

## Output

```
output/<CAMPAIGN>/toys/toy_seed<N>.npy   columns m2(KS π−), m2(KS π+), t/τ
output/<CAMPAIGN>/toys/toy_seed<N>.json  truth, seeds, model, acceptance, majorants, git commit
output/<CAMPAIGN>/norm/norm_seed<M>.npy  normalisation sample (+ .json, + caches .gram_*.npz, .amp_*.npy)
output/<CAMPAIGN>/fits/<RUN_TAG>/
    summary_mixing.csv, summary_dalitz.csv   one row per seed (values, errors, truth, pulls)
    pulls_*.png, pulls_*.txt                  pull study (mean, width, coverage, failures)
    seed<N>/fit_result.json                   everything about one fit
    seed<N>/projections.png                   if CREATE_FITTED_SAMPLE=1
    config.json, run_campaign.sh.used
```

## Things to know

- The normalisation sample must have the same acceptance and time window as the toys;
  the fit stops otherwise (`ALLOW_MISMATCH=1` to fit anyway, to test a wrong acceptance).
- The statistical precision of the normalisation is set by `NNORM_MIXING`.
- Amplitudes of the normalisation sample are cached next to it and reused by later fits.
- JAX runs in float64. Never set `JAX_ENABLE_X64=0`.
