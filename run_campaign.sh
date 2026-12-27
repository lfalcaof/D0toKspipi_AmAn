#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# run_campaign.sh — generate D0 -> KS0 pi+ pi- toys and/or fit them
#
# How to run (no environment needs to be sourced; the project venv is used):
#   nohup ./run_campaign.sh > run_campaign.log 2>&1 &
#
# Every setting below can also be overridden from the command line, e.g.
#   MODE=fit RUN_TAG=test SEED_END=5 ./run_campaign.sh
# or copy this file (e.g. my_campaign.sh), edit it and run the copy.
#
# Layout of a campaign (OUTPUT_ROOT, default output/):
#   output/<CAMPAIGN>/toys/toy_seed<N>.npy + .json      generated toys
#   output/<CAMPAIGN>/norm/norm_seed<M>.npy + .json     normalisation sample
#   output/<CAMPAIGN>/fits/<RUN_TAG>/                   fit results, pulls, logs
# =============================================================================

REPO="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO}/.venv/bin/python}"


# =============================================================================
# 1. Mode and campaign
# =============================================================================
#
#   generate      -> generate toys (and the normalisation sample) only
#   norm          -> generate the normalisation sample(s) only (NORM_SEEDS, NORM_DIR)
#   fit           -> fit existing samples only
#   generate+fit  -> both

MODE="${MODE:-generate+fit}"
CAMPAIGN="${CAMPAIGN:-my_toys}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO}/output}"
CAMPAIGN_DIR="${OUTPUT_ROOT}/${CAMPAIGN}"


# =============================================================================
# 2. Seeds (toys to generate and/or fit)
# =============================================================================
#
# SEED_LIST (e.g. "1,4,7-9") has priority over SEED_START..SEED_END.

SEED_START="${SEED_START:-1}"
SEED_END="${SEED_END:-10}"
SEED_LIST="${SEED_LIST:-}"
SEEDS="${SEED_LIST:-${SEED_START}-${SEED_END}}"


# =============================================================================
# 3. GPU controls (JAX)
# =============================================================================
#
# USE_GPU=1 runs on the CUDA device GPU_ID, USE_GPU=0 on the CPU
# (default: 1 if the machine has an NVIDIA GPU).
# GPU_MEMORY_GROWTH=1 allocates GPU memory on demand (XLA_PYTHON_CLIENT_PREALLOCATE
# =false) instead of reserving 75% of the GPU.

if command -v nvidia-smi > /dev/null; then DEFAULT_GPU=1; else DEFAULT_GPU=0; fi
export USE_GPU="${USE_GPU:-${DEFAULT_GPU}}"
export GPU_ID="${GPU_ID:-0}"
export GPU_MEMORY_GROWTH="${GPU_MEMORY_GROWTH:-1}"


# =============================================================================
# 4. Amplitude model
# =============================================================================
#
#   belle2018    analytic BaBar 2008 model with Belle 2018 couplings/lineshapes
#                (aman_examples.d02kspipi; agrees with the Belle C++ code to 1e-9)
#   belle_cache  the Belle C++ amplitude binned 500 x 500 (tests/data/belle_cache.root),
#                looked up per bin; no couplings: no Dalitz fit
#
# AMPLITUDE_MODEL is the model of the fit; GEN_AMPLITUDE_MODEL that of the toys.
# Component switches (true/false) apply to both (belle2018 only).

AMPLITUDE_MODEL="${AMPLITUDE_MODEL:-belle2018}"
GEN_AMPLITUDE_MODEL="${GEN_AMPLITUDE_MODEL:-${AMPLITUDE_MODEL}}"

A1_RHO770="${A1_RHO770:-true}"
A2_KSTAR892_MINUS="${A2_KSTAR892_MINUS:-true}"
A3_LASS_MINUS="${A3_LASS_MINUS:-true}"
A4_K2STAR1430_MINUS="${A4_K2STAR1430_MINUS:-true}"
A5_KSTAR1410_MINUS="${A5_KSTAR1410_MINUS:-true}"
A6_KSTAR1680_MINUS="${A6_KSTAR1680_MINUS:-true}"
A7_KSTAR892_PLUS="${A7_KSTAR892_PLUS:-true}"
A8_LASS_PLUS="${A8_LASS_PLUS:-true}"
A9_K2STAR1430_PLUS="${A9_K2STAR1430_PLUS:-true}"
A10_KSTAR1410_PLUS="${A10_KSTAR1410_PLUS:-true}"
A11_KSTAR1680_PLUS="${A11_KSTAR1680_PLUS:-true}"   # coupling 0 in the Belle model
A12_OMEGA="${A12_OMEGA:-true}"
A13_F2_1270="${A13_F2_1270:-true}"
A14_RHO1450="${A14_RHO1450:-true}"
A15_PIPI_SWAVE_KMATRIX="${A15_PIPI_SWAVE_KMATRIX:-true}"

MODEL_SWITCHES="rho770=${A1_RHO770},Kstar892minus=${A2_KSTAR892_MINUS},Kstarzero1430minus=${A3_LASS_MINUS},\
Kstartwo1430minus=${A4_K2STAR1430_MINUS},Kstar1410minus=${A5_KSTAR1410_MINUS},Kstar1680minus=${A6_KSTAR1680_MINUS},\
Kstar892plus=${A7_KSTAR892_PLUS},Kstarzero1430plus=${A8_LASS_PLUS},Kstartwo1430plus=${A9_K2STAR1430_PLUS},\
Kstar1410plus=${A10_KSTAR1410_PLUS},Kstar1680plus=${A11_KSTAR1680_PLUS},omega=${A12_OMEGA},\
ftwo1270=${A13_F2_1270},rho1450=${A14_RHO1450},Kmatrix=${A15_PIPI_SWAVE_KMATRIX}"


# =============================================================================
# 5. Toy generation (MODE=generate or generate+fit)
# =============================================================================
#
# True mixing parameters, flavour at production (D0 | D0bar), acceptance
# (none | sbi = fitted v4/SBI Dalitz x time acceptance | factorised = eps_DP(s) eps_t(t)
# from the same v4 function) and decay-time window t/tau.
# The normalisation sample (uniform Dalitz plot x exp(-t) x NORM_ACCEPTANCE, by default the
# acceptance of the toys) is generated for each of NORM_SEEDS (default: NORM_SEED) in
# NORM_DIR. One sample per toy: NORM_SEEDS="${SEEDS}" (the normalisation stream is
# independent of the toy stream of the same seed) and {seed} in INTEGRATION_PATH_*.

# EFFECTS: option file (YAML, options/README.md) with the acceptance, the time window
# and the pi pi asymmetry of the toys. It replaces ACCEPTANCE, TIME_MIN and TIME_MAX, and the
# toys get both flavours (TAG=both). EFFECTS=none: no option file,
# one flavour, ACCEPTANCE. NORM_EFFECTS: option file of the normalisation sample (default EFFECTS; a
# different one = wrong acceptance on purpose, needs ALLOW_MISMATCH=1).
# FIT_EFFECTS: pi pi asymmetry assumed by the fit (default: that of the normalisation sample).

EFFECTS="${EFFECTS:-options/run2_block8_LL.yaml}"
if [[ "${EFFECTS}" == none ]]; then EFFECTS=""; fi
NORM_EFFECTS="${NORM_EFFECTS:-${EFFECTS}}"
FIT_EFFECTS="${FIT_EFFECTS:-}"

X_TRUE="${X_TRUE:-0.004}"
Y_TRUE="${Y_TRUE:-0.0065}"
QOP_TRUE="${QOP_TRUE:-1.0}"
QOP_PHASE_TRUE="${QOP_PHASE_TRUE:-0.0}"
if [[ -n "${EFFECTS}" ]]; then TAG="${TAG:-both}"; else TAG="${TAG:-D0}"; fi
if [[ -n "${EFFECTS}" ]]; then ACCEPTANCE=none; else ACCEPTANCE="${ACCEPTANCE:-sbi}"; fi
TIME_MIN="${TIME_MIN:-0.5}"
TIME_MAX="${TIME_MAX:-8.0}"

NEVENTS_TOY="${NEVENTS_TOY:-1000000}"      # events per toy (after the acceptance)
GENERATE_NORM="${GENERATE_NORM:-1}"
NORM_SEED="${NORM_SEED:-1001}"
NEVENTS_NORM="${NEVENTS_NORM:-20000000}"   # events of the normalisation sample
NORM_SEEDS="${NORM_SEEDS:-${NORM_SEED}}"
NORM_DIR="${NORM_DIR:-${CAMPAIGN_DIR}/norm}"
if [[ -n "${NORM_EFFECTS}" ]]; then NORM_ACCEPTANCE=none; else NORM_ACCEPTANCE="${NORM_ACCEPTANCE:-${ACCEPTANCE}}"; fi


# =============================================================================
# 6. Fit inputs
# =============================================================================
#
# DATA_TEMPLATE contains {seed}. The integration (normalisation) samples must have the
# same acceptance and time window as the data (checked; ALLOW_MISMATCH=1 to override,
# e.g. SBI toys fitted with a factorised normalisation sample).
# They may also contain {seed}. By default: the samples of this campaign.

SEED_PLACEHOLDER='{seed}'   # inside ${VAR:-...} a literal {seed} would close the expansion
DATA_TEMPLATE="${DATA_TEMPLATE:-${CAMPAIGN_DIR}/toys/toy_seed${SEED_PLACEHOLDER}.npy}"
INTEGRATION_PATH_DALITZ="${INTEGRATION_PATH_DALITZ:-${NORM_DIR}/norm_seed${NORM_SEED}.npy}"
INTEGRATION_PATH_MIXING="${INTEGRATION_PATH_MIXING:-${NORM_DIR}/norm_seed${NORM_SEED}.npy}"
ALLOW_MISMATCH="${ALLOW_MISMATCH:-0}"
# two-flavour toys: weight the normalisation by the pi pi flavour factor 1 -/+ q
# (auto = when the option file has an asymmetry; 0 / 1 to force)
PIPI_WEIGHTS="${PIPI_WEIGHTS:-auto}"
# fraction f of the asymmetry known to the fit: weights 1 -/+ f q (1 = exact, 0 = none, > 1 = overcorrected)
PIPI_SCALE="${PIPI_SCALE:-1.0}"


# =============================================================================
# 7. Fit stages
# =============================================================================

RUN_DALITZ_FIT="${RUN_DALITZ_FIT:-0}"
RUN_MIXING_FIT="${RUN_MIXING_FIT:-1}"
CREATE_FITTED_SAMPLE="${CREATE_FITTED_SAMPLE:-0}"


# =============================================================================
# 8. Amplitude coefficients and floated parameters
# =============================================================================
#
# AMP_PARS_MODE: how the amplitude couplings enter the mixing fit
#   fixed_true_couplings     -> couplings fixed to the true (generator) values; only the
#                               mixing parameters float. Closure/acceptance tests only.
#   fit_couplings_and_mixing -> couplings floated together with the mixing parameters in
#                               the time-dependent fit (as on real data). Start values from
#                               the Dalitz fit if RUN_DALITZ_FIT=1, else the true couplings.
# (Fixing the couplings to a time-integrated Dalitz fit of the same sample is wrong: the
#  mixing is absorbed into them.)
# REFERENCE_COMPONENT: coupling fixed in the Dalitz fit ("auto" = rho770 if active).
# MIXING_FLOAT_PARAMS: among x_mix, y_mix, qp_abs, qp_phi (the others are fixed at INIT).

AMP_PARS_MODE="${AMP_PARS_MODE:-fixed_true_couplings}"
REFERENCE_COMPONENT="${REFERENCE_COMPONENT:-auto}"
MIXING_FLOAT_PARAMS="${MIXING_FLOAT_PARAMS:-x_mix,y_mix}"


# =============================================================================
# 9. Initial values and parameter bounds (minimiser only; not the truth)
# =============================================================================

X_MIX_INIT="${X_MIX_INIT:-0.0}";    X_MIX_LOW="${X_MIX_LOW:--0.2}";    X_MIX_HIGH="${X_MIX_HIGH:-0.2}"
Y_MIX_INIT="${Y_MIX_INIT:-0.0}";    Y_MIX_LOW="${Y_MIX_LOW:--0.05}";   Y_MIX_HIGH="${Y_MIX_HIGH:-0.05}"
QP_ABS_INIT="${QP_ABS_INIT:-1.0}";  QP_ABS_LOW="${QP_ABS_LOW:-0.20}";  QP_ABS_HIGH="${QP_ABS_HIGH:-2.00}"
QP_PHI_INIT="${QP_PHI_INIT:-0.0}";  QP_PHI_LOW="${QP_PHI_LOW:--0.50}"; QP_PHI_HIGH="${QP_PHI_HIGH:-0.50}"
DALITZ_COUPLING_LIMIT="${DALITZ_COUPLING_LIMIT:-20.0}"   # |Re|, |Im| of the couplings
USE_HESSE="${USE_HESSE:-1}"


# =============================================================================
# 10. Event counts and numerical normalisation (0 = all events of the file)
# =============================================================================

NFIT="${NFIT:-100000}"                # Dalitz fit events (first NFIT of each toy)
NTOYS="${NTOYS:-1000000}"             # events of the fitted sample
NNORM="${NNORM:-10000000}"            # Dalitz normalisation events
NFIT_MIXING="${NFIT_MIXING:-1000000}" # mixing fit events
NNORM_MIXING="${NNORM_MIXING:-20000000}"  # mixing normalisation events


# =============================================================================
# 11. Output and random seed
# =============================================================================

RUN_TAG="${RUN_TAG:-mixing_NFIT${NFIT_MIXING}_NNORM${NNORM_MIXING}_norm${NORM_SEED}}"
OUTPUT_DIR="${OUTPUT_DIR:-${CAMPAIGN_DIR}/fits/${RUN_TAG}}"
RANDOM_SEED="${RANDOM_SEED:-12345}"   # fitted-sample generation


# =============================================================================
# 12. Pre-run summary and execution
# =============================================================================

unset PYTHONPATH PYTHONHOME LD_PRELOAD LD_LIBRARY_PATH
cd "${REPO}"
[[ -x "${PYTHON_BIN}" ]] || { echo "[ERROR] python not found: ${PYTHON_BIN} (run: uv sync --all-groups --extra cuda)" >&2; exit 1; }
case "${MODE}" in generate|fit|generate+fit|norm) ;; *) echo "[ERROR] MODE must be generate, fit, generate+fit or norm" >&2; exit 1;; esac
truthy() { [[ "$1" == "1" || "$1" == "true" ]]; }
with_seed() { printf '%s' "$1" | sed "s/{seed}/$2/g"; }
seed_list() { "${PYTHON_BIN}" -c "import sys; sys.path.insert(0, 'Generator'); from generate import parse_seeds; print(' '.join(map(str, parse_seeds('${SEEDS}'))))"; }

START_TIME=$(date +%s)
echo "======================================================================"
echo "run_campaign.sh  $(date '+%Y-%m-%d %H:%M:%S')  on $(hostname)  git $(git -C "${REPO}" rev-parse --short HEAD 2>/dev/null)"
echo "======================================================================"
echo "MODE                    = ${MODE}"
echo "CAMPAIGN_DIR            = ${CAMPAIGN_DIR} -> $(readlink -f "${OUTPUT_ROOT}")/${CAMPAIGN}"
echo "SEEDS                   = ${SEEDS}"
echo "USE_GPU / GPU_ID        = ${USE_GPU} / ${GPU_ID}   (memory growth ${GPU_MEMORY_GROWTH})"
echo "AMPLITUDE_MODEL         = fit ${AMPLITUDE_MODEL}, generation ${GEN_AMPLITUDE_MODEL}"
echo "MODEL_SWITCHES          = ${MODEL_SWITCHES}"
if [[ "${MODE}" == generate* ]]; then
echo "--- generation"
echo "truth x, y, |q/p|, phi  = ${X_TRUE}, ${Y_TRUE}, ${QOP_TRUE}, ${QOP_PHASE_TRUE}   tag ${TAG}"
echo "EFFECTS                 = ${EFFECTS:-none (ACCEPTANCE ${ACCEPTANCE}, [${TIME_MIN}, ${TIME_MAX}))}"
echo "NEVENTS_TOY             = ${NEVENTS_TOY}"
fi
if [[ "${MODE}" == norm ]] || { [[ "${MODE}" == generate* ]] && truthy "${GENERATE_NORM}"; }; then
echo "--- normalisation"
echo "NORM_SEEDS, NEVENTS_NORM= ${NORM_SEEDS}, ${NEVENTS_NORM}"
echo "NORM_EFFECTS            = ${NORM_EFFECTS:-none (NORM_ACCEPTANCE ${NORM_ACCEPTANCE}, [${TIME_MIN}, ${TIME_MAX}))}"
echo "NORM_DIR                = ${NORM_DIR}"
fi
if [[ "${MODE}" == *fit ]]; then
echo "--- fit"
echo "DATA_TEMPLATE           = ${DATA_TEMPLATE}"
echo "INTEGRATION_PATH_DALITZ = ${INTEGRATION_PATH_DALITZ}"
echo "INTEGRATION_PATH_MIXING = ${INTEGRATION_PATH_MIXING}"
echo "FIT_EFFECTS             = ${FIT_EFFECTS:-those of the normalisation sample}"
echo "RUN_DALITZ/MIXING/FITTED= ${RUN_DALITZ_FIT} / ${RUN_MIXING_FIT} / ${CREATE_FITTED_SAMPLE}"
echo "AMP_PARS_MODE, reference= ${AMP_PARS_MODE}, ${REFERENCE_COMPONENT}"
echo "MIXING_FLOAT_PARAMS     = ${MIXING_FLOAT_PARAMS}"
echo "NFIT, NNORM             = ${NFIT}, ${NNORM}"
echo "NFIT_MIXING, NNORM_MIX. = ${NFIT_MIXING}, ${NNORM_MIXING}"
echo "OUTPUT_DIR              = ${OUTPUT_DIR}"
fi
echo "======================================================================"

# ------------------------------------------------------------------ generation
if [[ "${MODE}" == norm ]] || { [[ "${MODE}" == generate* ]] && truthy "${GENERATE_NORM}"; }; then
    mkdir -p "${NORM_DIR}" "${CAMPAIGN_DIR}/logs"
    cp "${BASH_SOURCE[0]}" "${CAMPAIGN_DIR}/logs/run_campaign.sh.norm.$(date +%Y%m%d_%H%M%S)"
    "${PYTHON_BIN}" -u Generator/generate.py --sample norm --seeds "${NORM_SEEDS}" \
        --nevents "${NEVENTS_NORM}" --acceptance "${NORM_ACCEPTANCE}" \
        --tmin "${TIME_MIN}" --tmax "${TIME_MAX}" --outdir "${NORM_DIR}" \
        ${NORM_EFFECTS:+--effects "${NORM_EFFECTS}"}
fi
if [[ "${MODE}" == generate* ]]; then
    mkdir -p "${CAMPAIGN_DIR}/toys" "${CAMPAIGN_DIR}/logs"
    cp "${BASH_SOURCE[0]}" "${CAMPAIGN_DIR}/logs/run_campaign.sh.generate.$(date +%Y%m%d_%H%M%S)"
    "${PYTHON_BIN}" -u Generator/generate.py --sample signal --seeds "${SEEDS}" \
        --nevents "${NEVENTS_TOY}" --model "${GEN_AMPLITUDE_MODEL}" --switches "${MODEL_SWITCHES}" \
        --x "${X_TRUE}" --y "${Y_TRUE}" --qop "${QOP_TRUE}" --qop-phase "${QOP_PHASE_TRUE}" \
        --tag "${TAG}" --acceptance "${ACCEPTANCE}" --tmin "${TIME_MIN}" --tmax "${TIME_MAX}" \
        --outdir "${CAMPAIGN_DIR}/toys" ${EFFECTS:+--effects "${EFFECTS}"}
fi

# ------------------------------------------------------------------ fit
if [[ "${MODE}" == *fit ]]; then
    echo "Checking input samples..."
    missing=0
    for seed in $(seed_list); do
        f="$(with_seed "${DATA_TEMPLATE}" "${seed}")"
        [[ -f "${f}" ]] || { echo "[ERROR] missing toy: ${f}" >&2; missing=$((missing + 1)); }
        if truthy "${RUN_DALITZ_FIT}"; then
            f="$(with_seed "${INTEGRATION_PATH_DALITZ}" "${seed}")"
            [[ -f "${f}" ]] || { echo "[ERROR] missing Dalitz normalisation sample: ${f}" >&2; missing=$((missing + 1)); }
        fi
        if truthy "${RUN_MIXING_FIT}"; then
            f="$(with_seed "${INTEGRATION_PATH_MIXING}" "${seed}")"
            [[ -f "${f}" ]] || { echo "[ERROR] missing mixing normalisation sample: ${f}" >&2; missing=$((missing + 1)); }
        fi
    done
    (( missing == 0 )) || { echo "[ERROR] ${missing} file(s) missing. Aborting." >&2; exit 1; }
    echo "All input samples found."
    if [[ -e "${OUTPUT_DIR}/summary_mixing.csv" || -e "${OUTPUT_DIR}/summary_dalitz.csv" ]]; then
        echo "[ERROR] ${OUTPUT_DIR} already has fit results; choose another RUN_TAG or remove it." >&2
        exit 1
    fi
    mkdir -p "${OUTPUT_DIR}"
    cp "${BASH_SOURCE[0]}" "${OUTPUT_DIR}/run_campaign.sh.used"
    b() { truthy "$1" && echo 1 || echo 0; }
    "${PYTHON_BIN}" -u Fitter/run_fit.py \
        --data-template "${DATA_TEMPLATE}" --seeds "${SEEDS}" \
        --norm-dalitz "${INTEGRATION_PATH_DALITZ}" --norm-mixing "${INTEGRATION_PATH_MIXING}" \
        --output-dir "${OUTPUT_DIR}" --model "${AMPLITUDE_MODEL}" --switches "${MODEL_SWITCHES}" \
        --reference "${REFERENCE_COMPONENT}" --amp-pars-mode "${AMP_PARS_MODE}" \
        --run-dalitz "$(b "${RUN_DALITZ_FIT}")" --run-mixing "$(b "${RUN_MIXING_FIT}")" \
        --fitted-sample "$(b "${CREATE_FITTED_SAMPLE}")" \
        --nfit "${NFIT}" --nnorm "${NNORM}" --nfit-mixing "${NFIT_MIXING}" \
        --nnorm-mixing "${NNORM_MIXING}" --ntoys "${NTOYS}" \
        --mixing-float "${MIXING_FLOAT_PARAMS}" \
        --mix-par "x_mix=${X_MIX_INIT},${X_MIX_LOW},${X_MIX_HIGH}" \
        --mix-par "y_mix=${Y_MIX_INIT},${Y_MIX_LOW},${Y_MIX_HIGH}" \
        --mix-par "qp_abs=${QP_ABS_INIT},${QP_ABS_LOW},${QP_ABS_HIGH}" \
        --mix-par "qp_phi=${QP_PHI_INIT},${QP_PHI_LOW},${QP_PHI_HIGH}" \
        --dalitz-limit "${DALITZ_COUPLING_LIMIT}" --use-hesse "${USE_HESSE}" \
        --random-seed "${RANDOM_SEED}" --allow-mismatch "$(b "${ALLOW_MISMATCH}")" \
        --pipi-weights "${PIPI_WEIGHTS}" --pipi-scale "${PIPI_SCALE}" \
        ${FIT_EFFECTS:+--effects "${FIT_EFFECTS}"}
    "${PYTHON_BIN}" Fitter/analyze_campaign.py "${OUTPUT_DIR}"
fi

ELAPSED=$(( $(date +%s) - START_TIME ))
echo "Done in $((ELAPSED / 60)) min $((ELAPSED % 60)) s."
