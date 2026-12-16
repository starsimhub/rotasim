#!/usr/bin/env bash
# dk03: how its outputs and figures were produced (written at close, 2026-12-16; jobs.jsonl records each submission).
# The fits run on Coiled through dk01's launcher, which bundles this folder's target_eq.py with dk02's fast.py and
# dk01's sampler; settings in config.yaml. Needs COILED_STORAGE_ACCOUNT in the environment (never in a file).
set -euo pipefail
cd "$(dirname "$0")/../dk01_india_cohort_smc_slice"
C=20261216-rotasim-smc-slice
ARGS=(--run dk03-n20k --target eq --container "$C" --particles 20000 --max-sweeps 30)
uv run python launch.py submit --yes "${ARGS[@]}" --replicates 4 --vm-type Standard_F32als_v7 \
  --spot-policy spot --max-retries 12 --job-timeout "12 hours" --sec-per-eval 0.0058
# (2026-12-16: replicate 2 lost its spot VM; after the worker-pool fix it was resubmitted alone with --only 2)
uv run python launch.py status  "${ARGS[@]}" --replicates 4
uv run python launch.py collect "${ARGS[@]}" --replicates 4          # writes outputs/dk03-n20k/ under dk01
mv outputs/dk03-n20k/r0* outputs/dk03-n20k/summary.txt outputs/dk03-n20k/comparison.csv ../dk03_india_cohort_smc_eq/outputs/dk03-n20k/ 2>/dev/null || true
uv run python analyze.py ../dk03_india_cohort_smc_eq/outputs/dk03-n20k  # summary.txt, comparison.csv
cd ../dk03_india_cohort_smc_eq
PYTHONDONTWRITEBYTECODE=1 uv run --project ../dk01_india_cohort_smc_slice python figures.py
