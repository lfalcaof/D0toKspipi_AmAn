# Fitter

`Fitter/run_fit.py` fits a series of toys (all seeds in one process), with:

- a **time-integrated Dalitz fit** of the complex couplings (`Fitter/dalitz_fit.py`,
  optional), and/or
- the **time-dependent mixing fit** of $x$, $y$, $|q/p|$, $\arg(q/p)$
  (`Fitter/mixing_fit.py`).

It is followed by the pull analysis of the campaign (`Fitter/analyze_campaign.py`).

## Likelihood

The normalisation sample has the same acceptance as the data and density $e^{-t}\varepsilon$,
uniform in the Dalitz plot. The normalisation integral is therefore a mean over its
$N_\mathrm{norm}$ events:

$$
-\ln L(x, y, q/p) = -\sum_{i \in \mathrm{data}} \ln I_\mathrm{rel}(s_i, t_i)
  + N_\mathrm{data} \ln \left\langle I_\mathrm{rel} \right\rangle_\mathrm{norm}.
$$

The data terms $\ln\varepsilon - t$ do not depend on the parameters and are dropped.
The acceptance therefore never has to be known as a function, only through the
normalisation sample. Data events must lie inside
the window of the normalisation sample.

## Caches

The amplitudes are computed once per sample and kept on the device (JAX):

- **Mixing cache:** $A$ and $\bar A$ of the data and of the normalisation sample. With
  fixed amplitudes, the rate is then a cheap function of the four mixing parameters only
  ({func}`kspipi.rate.rate_jax`).
- **Linear basis:** with floated couplings, $A = \sum_k c_k B_k$. The basis amplitudes $B_k$
  (and $\bar B_k$) of data and normalisation sample are cached, and $A = c\cdot B$ is
  recomputed on the device at every likelihood call. The reference component (overall
  scale and phase) and the K-matrix (coefficient 1, production parameters at their
  generation values) stay fixed.
- **Dalitz fit:** the Gram matrix $G_{kl} = \langle B_k^* B_l\rangle_\mathrm{norm}$ is stored on
  disk next to the normalisation sample.

JAX compiles once per array shape. Inputs are therefore evaluated in padded chunks of
fixed size ({func}`kspipi.jaxutil.evaluate`).

## Treatment of the couplings

`--amp-pars-mode` (`AMP_PARS_MODE` in `run_campaign.sh`):

`fixed_true_couplings`
: Couplings fixed to the generation values; only the mixing parameters float. For tests of the
  fit and of the effects.

`fit_couplings_and_mixing`
: Couplings floated together with the mixing parameters in the time-dependent fit
  (`belle2018` model). This is what is done on real data.

Fixing the couplings to a time-integrated Dalitz fit of the same sample is **wrong**: the
time-integrated rate contains the mixing terms at first order, and they are absorbed into
the couplings, which pulls $x$ and $y$ towards 0.

## Two-flavour samples

Samples with both flavours (column `flav`, metadata tag `both`) are fitted as the sum
of a $D^0$ and a $\bar D^0$ likelihood, each with its own normalisation, sharing the mixing
parameters and couplings. $\bar D^0$ events are stored in the CP-conjugate frame
($s_+ \leftrightarrow s_-$) and the normalisation sample is swapped in the same way. The
$\pi\pi$ detection-asymmetry factor $1 \mp q(s,t)$ is applied as a weight of the
normalisation (`--pipi-weights`).

## Outputs and pulls

`--output-dir` contains:

- `config.json`;
- `summary_mixing.csv` and `summary_dalitz.csv`, one row per seed with value, error,
  truth and pull;
- `seed<N>/fit_result.json`;
- `seed<N>/fitted_sample.npy` with projections, if requested.

`analyze_campaign.py` then writes the pull mean and width with their uncertainties, the
68% coverage and the failure rate (`pulls_mixing.txt`, `pulls_mixing.png`).

```bash
python Fitter/run_fit.py --data-template output/MyCampaign/toys/toy_seed{seed}.npy \
    --seeds 1-100 --norm-mixing output/MyCampaign/norm/norm_seed{seed}.npy \
    --amp-pars-mode fit_couplings_and_mixing --nfit-mixing 0 --nnorm-mixing 0 \
    --output-dir output/MyCampaign/fits/floated
python Fitter/analyze_campaign.py output/MyCampaign/fits/floated
```

## Modules

```{eval-rst}
.. automodule:: run_fit
   :members: main, NormCache, fit_both_flavours, acceptance_of, check_compatible

.. automodule:: mixing_fit
   :members:

.. automodule:: dalitz_fit
   :members:

.. automodule:: minimize
   :members:

.. automodule:: fitted_sample
   :members:

.. automodule:: analyze_campaign
   :members: analyse
```
