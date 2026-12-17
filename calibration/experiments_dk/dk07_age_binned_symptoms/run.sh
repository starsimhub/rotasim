#!/usr/bin/env bash
# dk07_age_binned_symptoms: how its outputs and figures were produced (written at close, 2026-12-17; jobs.jsonl records each submission).
# Needs COILED_STORAGE_ACCOUNT in the environment (never in a file). Run from this folder.
set -euo pipefail
cd "$(dirname "$0")"
C=20261216-rotasim-smc-slice
uv sync --frozen
uv run python launch.py submit --yes --run dk07-n20k --container $C --replicates 2 --particles 20000 --max-sweeps 30 --vm-type Standard_F32als_v7 --spot-policy spot --max-retries 12 --job-timeout "12 hours" --sec-per-eval 0.0058
uv run python launch.py submit --yes --run dk07-n20k-r23 --only 2,3 --container $C --particles 20000 --max-sweeps 30 --vm-type Standard_F32als_v7 --spot-policy spot --max-retries 12 --job-timeout "12 hours" --sec-per-eval 0.0058
uv run python launch.py collect --run dk07-n20k --container $C --replicates 2 --particles 20000 --max-sweeps 30
uv run python launch.py collect --run dk07-n20k-r23 --only 2,3 --container $C --particles 20000 --max-sweeps 30
mkdir -p outputs/dk07-pooled; for f in outputs/dk07-n20k/r0* outputs/dk07-n20k-r23/r0*; do ln -sfn "../$(basename $(dirname $f))/$(basename $f)" outputs/dk07-pooled/$(basename $f); done
uv run python analyze.py outputs/dk07-pooled
PYTHONDONTWRITEBYTECODE=1 uv run python figures.py outputs/dk07-pooled
(cd .. && uv run --project dk04_india_cohort_corrected_targets python compare_models.py)   # track-level comparison of dk04-dk07
