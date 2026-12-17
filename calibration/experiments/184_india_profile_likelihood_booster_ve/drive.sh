#!/bin/bash
# Exp 184: wait for the exp180 India extension to finish (frees ~56 cores), then run the four profiles in parallel (12 workers each, 7 grid points sequentially), then the forecasts.
cd "$(dirname "$0")"; PY=$HOME/ukvenv/bin/python
while tmux has-session -t mcmc180_flat2 2>/dev/null; do sleep 60; done
for P in sus_after_1 sus_r2 sus_r3 p_symp_order2; do
  ( for g in 0 1 2 3 4 5 6; do WORKERS=12 $PY profile_fit.py $P $g >> outputs/run_fit_$P.log 2>&1; done ) &
done
wait
WORKERS=48 $PY run_forecast.py > outputs/run_forecast.log 2>&1
echo done > outputs/drive_done.txt
