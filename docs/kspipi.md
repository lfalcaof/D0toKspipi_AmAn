# Shared package `kspipi`

Code used by both the generator and the fitter (`src/kspipi/`). The model, mixing,
phase-space and parametric-acceptance building blocks come from `aman_examples`
(commit `9c40613`).

| module | content |
|---|---|
| {mod}`kspipi.models` | amplitude models (`belle2018` linear basis, `belle_cache` lookup), component switches, couplings |
| {mod}`kspipi.rate` | time-dependent rate $I_\mathrm{rel}$ (numpy and JAX) and its bound |
| {mod}`kspipi.phasespace` | uniform Dalitz × truncated-exponential sampling |
| {mod}`kspipi.acceptance` | acceptance models bounded by 1 (`none`, `sbi`, `factorised`) |
| {mod}`kspipi.factorised` | factorised approximation of the v4 acceptance |
| {mod}`kspipi.effects` | option files: acceptance maps, time window, $\pi\pi$ asymmetry, secondaries |
| {mod}`kspipi.samples` | sample files (`.npy` + `.json`) |
| {mod}`kspipi.jaxutil` | evaluation on padded fixed-size chunks (one JAX compilation) |
| {mod}`kspipi.gpu` | backend selection (`USE_GPU`, `GPU_ID`, `GPU_MEMORY_GROWTH`) |
| {mod}`kspipi.plotstyle` | common matplotlib style |

## Conventions

| quantity | convention |
|---|---|
| particle labels | a = π⁻, b = K⁰ₛ, c = π⁺ |
| Dalitz variables | $m^2_- = m^2(K^0_S\pi^-) = s_{ab}$, $m^2_+ = m^2(K^0_S\pi^+) = s_{bc}$ |
| CP conjugation | $\bar A(m^2_-, m^2_+) = A(m^2_+, m^2_-)$ |
| mass eigenstates | $D_{1,2} = p D^0 \pm q \bar D^0$ |
| mixing | $x = (m_1 - m_2)/\Gamma$, $y = (\Gamma_1 - \Gamma_2)/(2\Gamma)$ |
| time | $t$ in units of $\tau$ |
