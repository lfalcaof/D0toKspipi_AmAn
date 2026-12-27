# Generator

`Generator/generate.py` produces two kinds of samples, both with the decay time
$t$ in units of $\tau$ inside a window $[t_\mathrm{min}, t_\mathrm{max})$ (default
$[0.5, 8)$):

| sample | density |
|---|---|
| `signal` (toy) | $I_\mathrm{rel}(A, \bar A, t;\, x, y, q/p, \mathrm{tag})\; e^{-t}\; \varepsilon(s, t)$ |
| `norm` (normalisation) | $e^{-t}\; \varepsilon(s, t)$, uniform in the Dalitz plot |

Here $s = (m^2_-, m^2_+)$ with $m^2_\pm = m^2(K^0_S\pi^\pm)$, and $\varepsilon$ is the
acceptance. A normalisation sample with the same acceptance as the data turns the
likelihood normalisation into a plain mean of the rate over its events (see
{doc}`fitter`). The acceptance itself is therefore never evaluated in the fit.

## Time-dependent rate

{mod}`kspipi.rate`, with $D_{1,2} = p D^0 \pm q \bar D^0$,
$x = (m_1 - m_2)/\Gamma$ and $y = (\Gamma_1 - \Gamma_2)/(2\Gamma)$. For a $D^0$ tag the
direct amplitude is $A$ and the mixed one is $(q/p)\bar A$. With
$a_{1,2} = (\mathrm{direct} \pm \mathrm{mixed})/2$:

$$
I_\mathrm{rel}(t) = |a_1|^2 e^{-y t} + |a_2|^2 e^{+y t}
  + 2\,\mathrm{Re}\!\left(a_1 a_2^* e^{-i x t}\right) = |\mathcal{M}(t)|^2 e^{+t}.
$$

$\bar A(m^2_-, m^2_+) = A(m^2_+, m^2_-)$ (no direct CP violation). This is the same
convention as {func}`aman_examples.mixing.conjugate_amplitude`.

## Accept-reject with fixed majorants

Events are drawn uniformly in the Dalitz plot and from $e^{-t}$ truncated to the window
({class}`kspipi.phasespace.DomainSampler`). They are then kept in two independent steps:

1. **Acceptance.** Keep with probability $\varepsilon(s, t) \le 1$. Every acceptance model is
   built so that it is bounded by 1, so this step is exact and needs no majorant.
2. **Rate** (signal only). Keep with probability $I_\mathrm{rel}/M_I$, where
   $M_I = \texttt{safety} \times \max I_\mathrm{rel}$ over a pilot sample (4M events, safety 1.2).
   Every batch is checked: if any event exceeds $M_I$, the sample restarts with a larger
   majorant. All kept events therefore share the same majorant, unlike a per-bunch
   hit-and-miss.

Random numbers come from numpy PCG64 with `SeedSequence([seed, stream])`, where the stream
is 0 for signal and 1 for norm. A toy and a normalisation sample never share random
numbers, and each seed is reproducible on its own.

## Amplitude models

{mod}`kspipi.models`:

- `belle2018`: the analytic model of {mod}`aman_examples.d02kspipi` (BaBar 2008
  parametrisation with Belle 2018 couplings; agrees with the Belle C++ code to $10^{-9}$).
  It is written as a linear basis $A = \sum_k c_k B_k$, so the couplings can be floated
  in the fit. Components can be switched off (`--switches omega=0,...`).
- `belle_cache`: the Belle C++ amplitude on a $500\times500$ grid, looked up per bin.

## Acceptance models

The acceptance, the time window and the $\pi\pi$ asymmetry are read from an option file
(`--effects`, {doc}`effects`). For toys of one flavour, `--acceptance` selects a parametric
acceptance ({mod}`kspipi.acceptance`) without option file:

| name | $\varepsilon(s, t)$ |
|---|---|
| `none` | 1 inside the time window |
| `sbi` | v4 parametric (SBI) acceptance in $(s_+, s_0, t)$ ({mod}`aman_examples.parametric_acceptance`), divided by a rigorous bound of its time factor |
| `factorised` | $\varepsilon_\mathrm{DP}(s)\,\varepsilon_t(t)$ with the same marginals as `sbi` and no time–Dalitz correlation ({mod}`kspipi.factorised`) |

With an option file and `--tag both` a toy has both flavours, split 50/50, with
$\bar D^0$ events stored CP-conjugated ($s_+ \leftrightarrow s_-$). The flavour-dependent factor
$1 - \mathrm{flav}\cdot q(s,t)$ of the $\pi\pi$ asymmetry is part of the detection probability. In the
fit it enters as a weight of the normalisation sample.

With `secondaries` in the option file, a fraction $f$ of the events of a toy are $D$ mesons from
b-hadron decays, whose decay time is measured from the primary vertex: $t = t_D + u$, with $u$
exponential of mean $T$ (`extra_time`). Their density is

$$
\varepsilon(s,t)\,\bigl(1 - \mathrm{flav}\cdot q(s,t)\bigr)
\int_0^{t} I_\mathrm{rel}(s, t_D)\, e^{-t_D}\, \frac{e^{-(t-t_D)/T}}{T}\,\mathrm{d}t_D .
$$

## Output

Each seed produces `<outdir>/toy_seed<N>.npy` (or `norm_seed<N>.npy`): float64 columns
$m^2(K^0_S\pi^-)$, $m^2(K^0_S\pi^+)$, $t/\tau$, plus `flav` and `pipi_asymm` for
two-flavour toys, and `secondary` and `t_true` ($t_D$) for toys with secondaries. Next to it, `.json` holds the truth, model, acceptance, majorant,
counts, seeds and git commit ({mod}`kspipi.samples`).

```bash
python Generator/generate.py --sample signal --seeds 1-10 --nevents 1000000 --tag both \
    --effects options/run2_block8_LL.yaml --x 0.004 --y 0.0065 --outdir output/MyCampaign/toys
python Generator/generate.py --sample norm --seeds 1 --nevents 20000000 \
    --effects options/run2_block8_LL.yaml --outdir output/MyCampaign/norm
```

## Module

```{eval-rst}
.. automodule:: generate
   :members: Generator, parse_seeds
```
