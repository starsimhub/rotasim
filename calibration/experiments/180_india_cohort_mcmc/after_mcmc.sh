#!/bin/bash
# waits for both zebra MCMC sessions, pulls chains, runs the analysis, then launches the exp181 flat-prior forecast (60 draws, local)
P=$HOME/Downloads/zebra_akraay.pem; Z=akraay@20.14.72.192; H="$(cd "$(dirname "$0")" && pwd)"
until [ "$(ssh -i $P $Z 'tmux ls 2>/dev/null | grep -c mcmc180')" = "0" ]; do sleep 60; done
rsync -az -e "ssh -i $P" "${Z}:rotasim/rotasim/calibration/experiments/180_india_cohort_mcmc/outputs/" "$H/outputs/"
cd "$H" && python3 analyze.py 0.5 > outputs/analysis_burn0.5.txt 2>&1
cd "$H/../181_india_posterior_booster_forecast" && PRIOR=flat NDRAW=60 WORKERS=10 python3 run_forecast.py > outputs/run_post_flat.log 2>&1
echo finished > "$H/outputs/after_mcmc_done.txt"
