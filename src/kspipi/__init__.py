"""D0 -> KS pi+ pi- time-dependent toys: code shared by the generator and the fitter.

Modules:
    models      amplitude models (analytic Belle 2018 or the binned belle_cache), component
                switches, couplings, linear basis
    effects     option files: acceptance, time window and pi pi asymmetry chosen by the user
    acceptance  parametric (v4/SBI) acceptance with a guaranteed majorant
    factorised  factorised approximation of the v4 acceptance
    rate        time-dependent rate with mixing (numpy and jax), relative to exp(-t)
    phasespace  uniform Dalitz plot x truncated exponential sampling (numpy Generator)
    samples     sample files (.npy columns m2(KS pi-), m2(KS pi+), t/tau) and metadata
    gpu         backend selection from USE_GPU / GPU_ID / GPU_MEMORY_GROWTH
"""
