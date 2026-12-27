# Option files

An option file says which experimental effects go into the toys, the normalisation sample and the
fit, and with which maps:

```bash
EFFECTS=options/run2_block8_LL.yaml CAMPAIGN=my_toys ./run_campaign.sh
```

| File | Effects |
|---|---|
| `run2_block8_LL.yaml`, `run2_block8_DD.yaml` | Dalitz-plot and decay-time acceptance, their correlation, ππ detection asymmetry (LL is the default of `run_campaign.sh`) |
| `run2_block8_LL_simtime.yaml`, `run2_block8_DD_simtime.yaml` | the same with the decay-time acceptance of the simulation |
| `run2_block8_LL_secondaries.yaml` | `run2_block8_LL.yaml` with 4% of secondaries (illustrative values) |
| `run3_sbi.yaml` | parametric acceptance in the Dalitz plot and time |
| `flat.yaml` | none |

**Your own maps:** copy a file, set `maps_dir` to the directory of your ROOT files, and list the
histograms. `examples/custom_effects.yaml` is a complete example with invented maps. Relative paths of
`EFFECTS` start at the root of the repository, those of `maps_dir` at the option file.

| Key | Meaning |
|---|---|
| `format` | 1 |
| `name`, `description` | free text (the name goes into the metadata of the samples) |
| `maps_dir` | directory of the maps; environment variables allowed; relative to the option file |
| `time_window` | `[min, max)` in t/tau |
| `frame` | `cp_conjugated` (the only one implemented): D0bar stored with s+ and s- swapped, maps are functions of the stored point |
| `acceptance` | list of maps or models, multiplied; none = flat. 0 outside the axes |
| `pipi_asymmetry` | one map q: D0 weighted by 1 - q, D0bar by 1 + q. Outermost bin outside the axes |
| `secondaries` | D mesons from b-hadron decays in the toys (below) |

Keys of a map:

| Key | Meaning |
|---|---|
| `file`, `histogram` | ROOT file (relative to `maps_dir`) and TH1/TH2/TH3 in it |
| `axes` | variable of each axis, in order: `m2_kspip`, `m2_kspim`, `m2_pipi`, `cos_theta`, `abs_cos_theta`, `t` |
| `interpolation` | `bin` (default, bin content) or `linear` (between bin centres) |
| `normalise` | acceptance only: `none` (default, values must be in [0, 1]) or `max` (divide by the maximum) |
| `md5` | optional; the file is refused if it differs |
| `source` | optional; where the file comes from, shown if it is missing |
| `sign`, `scale` | asymmetry only: `cos_theta` multiplies by sign(cos theta); `scale` multiplies the map |

Instead of a map, an item of `acceptance` can be a formula: `{model: sbi}` (parametric acceptance in
the Dalitz plot and time) or `{model: factorised}` (same projections, no time–Dalitz correlation).

`secondaries` has two keys, both required:

| Key | Meaning |
|---|---|
| `fraction` | fraction of secondaries among the events of the toy, i.e. after all cuts and inside the time window |
| `extra_time` | mean of the (exponential) time added by the flight of the b hadron, in units of tau |

The decay time of a secondary D is measured from the primary vertex, so it is too long: t = t_D + extra.
The D mixes during t_D; the acceptance, the asymmetry and the time window depend on t. The fraction
grows with t, the faster the larger `extra_time`: for 0.6 by a factor 3.5 between t = 0.5 and 8. The
toys get the columns `secondary` (0 / 1) and `t_true` (t_D). Normalisation samples and the fit always
describe prompt decays: the bias of the fit is the effect of neglecting the secondaries.

A misspelt or unknown key is an error. Resolutions are not implemented yet.

Different effects in the fit, on purpose:

- wrong acceptance: `NORM_EFFECTS=<other file> ALLOW_MISMATCH=1`;
- partial correction of the asymmetry: `FIT_EFFECTS=<same acceptance, other scale>` or `PIPI_SCALE=0.8`.

The metadata of each sample contain the options used and an identifier built from the content of
the maps, so toys and normalisation are compared by what was applied, not by file name.
