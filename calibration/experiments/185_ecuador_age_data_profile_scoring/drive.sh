#!/bin/bash
# Exp 185 stage 2: four profiles in parallel (36 workers each), 5 grid points sequentially, then the forecasts.
cd "$(dirname "$0")"; PY=$HOME/ukvenv/bin/python
for P in sus_after_1 sus_r2 sus_r3 p_symp_order2; do
  ( for g in 0 1 3 5 6; do WORKERS=36 $PY profile_fit_ecu.py $P $g >> outputs/run_fit_ecu_$P.log 2>&1; done ) &
done
wait
WORKERS=60 $PY run_forecast_ecu.py > outputs/run_forecast_ecu.log 2>&1
echo done > outputs/drive_done.txt
