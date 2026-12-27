# D0 → K⁰ₛ π⁺ π⁻ toys

Generate toys of $D^0 \to K^0_S \pi^+ \pi^-$ with charm mixing and CP violation, add the
experimental effects you choose, and fit the mixing parameters $x$, $y$, $|q/p|$ and $\phi$ with a
time-dependent amplitude fit. The effects (acceptance in the Dalitz plot and decay time, $\pi\pi$
detection asymmetry) are described by an **option file**, with the maps in this repository or
with your own.

Start with {doc}`quickstart`; to use your own maps see {doc}`effects`.

The code is built on [AmpForm](https://ampform.rtfd.io) and
[TensorWaves](https://tensorwaves.rtfd.io) of [ComPWA](https://compwa.github.io), with
[JAX](https://jax.readthedocs.io) as backend (CPU or GPU, float64). The model, mixing,
phase-space and parametric-acceptance building blocks (`aman_examples`) come from Maurizio
Martinelli's [aman-examples](https://cpviolation.github.io/aman-examples).

```{figure} _static/workflow.svg
:width: 100%

Generator, samples and fitter. The same `kspipi` modules (amplitude model, acceptance,
rate) are used on both sides.
```

```{toctree}
:maxdepth: 2
:caption: Toys and fits

quickstart
effects
campaigns
generator
fitter
kspipi
```

```{toctree}
:maxdepth: 2
:caption: Building blocks (from aman-examples)

belle-model
toy-fit
mixing
mixing-cpv
acceptance
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
```
