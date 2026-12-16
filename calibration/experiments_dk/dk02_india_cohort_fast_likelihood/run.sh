#!/usr/bin/env bash
# Reproduces dk02's outputs/ and figures/ (written at close, 2026-12-16, from the scripts' own usage lines and the
# output file names; the study itself was run script by script). Settings: config.yaml. About 1 h on 6 cores.
#   bash run.sh            # from this folder
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1           # keep __pycache__ out of the other experiments' folders
REPO="$(git rev-parse --show-toplevel)"
PY=(uv run --project "$REPO" python)

"${PY[@]}" check_pieces.py                                     # generators, dose map, exp148 fits
"${PY[@]}" parity.py 1200 2026 6                               # uniform prior  -> outputs/parity_2026_1200.npz
SAMPLES=../../experiments/180_india_cohort_mcmc/outputs/posterior_samples_flat.npy \
  "${PY[@]}" parity.py 600 180 6                               # exp180 posterior -> outputs/parity_post_180_600.npz
for f in outputs/parity_2026_1200.npz outputs/parity_post_180_600.npz; do
  "${PY[@]}" parity_mode.py "$f" lsoda 6                       # exact-reproduction mode
  "${PY[@]}" analyze_parity.py "$f"
done
"${PY[@]}" parity_mode.py outputs/parity_2026_1200.npz integrate 6
"${PY[@]}" diagnose.py outputs/parity_2026_1200.npz            # -> *_slowmode.npy
"${PY[@]}" profile_ref.py; "${PY[@]}" profile_fast.py
for f in outputs/parity_2026_1200.npz outputs/parity_post_180_600.npz; do   # Starsim v4, own env
  VIRTUAL_ENV= uv run --project starsim_env python starsim_phase1.py "$f" 2000
done 2>&1 | tee outputs/starsim_compare.log
uv run --project ../dk01_india_cohort_smc_slice python figures.py
