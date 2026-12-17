#!/bin/bash
# Exp 188: wait for the exp187 Bangladesh run, then four Malawi profiles in parallel (36 workers each), five grid points each, then the forecasts.
cd "$(dirname "$0")"; PY=$HOME/ukvenv/bin/python
while tmux has-session -t bgd187 2>/dev/null; do sleep 30; done
for P in sus_after_1 sus_r2 sus_r3 p_symp_order2; do ( for g in 3 0 6 1 5; do WORKERS=36 $PY profile_fit.py $P $g >> outputs/run_fit_$P.log 2>&1; done ) & done; wait
WORKERS=60 $PY run_forecast.py > outputs/run_forecast.log 2>&1
echo done > outputs/drive_done.txt
