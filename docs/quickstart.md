# Quick start

With [uv](https://docs.astral.sh/uv/) (Linux or macOS):

```bash
git clone https://github.com/lfalcaof/D0toKspipi_AmAn.git
cd D0toKspipi_AmAn
uv sync --group test --group notebooks     # add --extra cuda for NVIDIA GPUs (Linux)
```

Generate two small toys with the default effects and fit $x$ and $y$:

```bash
CAMPAIGN=first SEED_END=2 NEVENTS_TOY=50000 NEVENTS_NORM=500000 ./run_campaign.sh
```

The results are in `output/first/fits/`: one row per toy in `summary_mixing.csv`, and
`pulls_mixing.txt` compares them with the true values.

## Choose the effects

```bash
EFFECTS=options/run2_block8_DD.yaml CAMPAIGN=dd ./run_campaign.sh     # other maps
EFFECTS=options/run3_sbi.yaml CAMPAIGN=sbi ./run_campaign.sh          # parametric acceptance
EFFECTS=options/flat.yaml CAMPAIGN=flat ./run_campaign.sh             # no effect
```

With your own maps (this example writes invented ones first):

```bash
uv run python examples/make_custom_maps.py
EFFECTS=examples/custom_effects.yaml CAMPAIGN=custom ./run_campaign.sh
```

## Test an imperfect knowledge of an effect

A fit that assumes the wrong acceptance, here the decay-time acceptance of the simulation:

```bash
EFFECTS=options/run2_block8_LL.yaml NORM_EFFECTS=options/run2_block8_LL_simtime.yaml \
    ALLOW_MISMATCH=1 CAMPAIGN=wrong_time ./run_campaign.sh
```

A fit that corrects only 80% of the $\pi\pi$ asymmetry:

```bash
MODE=fit CAMPAIGN=dd EFFECTS=options/run2_block8_DD.yaml PIPI_SCALE=0.8 RUN_TAG=partial ./run_campaign.sh
```
