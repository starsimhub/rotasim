#!/usr/bin/env bash
# dk04_india_cohort_corrected_targets: how its outputs and figures were produced (written at close, 2026-12-17; jobs.jsonl records each submission).
# Needs COILED_STORAGE_ACCOUNT in the environment (never in a file). Run from this folder.
set -euo pipefail
cd "$(dirname "$0")"
C=20261216-rotasim-smc-slice
uv sync --frozen
uv run python launch.py submit --yes --run dk04-n20k --container $C --replicates 4 --particles 20000 --max-sweeps 30 --vm-type Standard_F32als_v7 --spot-policy spot --max-retries 12 --job-timeout "12 hours" --sec-per-eval 0.0058
uv run python launch.py collect --run dk04-n20k --container $C --replicates 4 --particles 20000 --max-sweeps 30
uv run python analyze.py outputs/dk04-n20k
PYTHONDONTWRITEBYTECODE=1 uv run python figures.py outputs/dk04-n20k
