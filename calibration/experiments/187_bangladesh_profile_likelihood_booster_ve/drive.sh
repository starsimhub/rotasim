#!/bin/bash
# Exp 187: wait for the exp185 India refits to finish, then (0) take profile, (1) four profiles at take 0.6, (2) if the take-0.6 cost is above 5 log-lik, sus_after_1 and sus_r2 at take 0.9. Each stage is followed by its forecasts.
cd "$(dirname "$0")"; PY=$HOME/ukvenv/bin/python
while tmux has-session -t ecu185b 2>/dev/null; do sleep 30; done
for g in 0 1 2 3; do WORKERS=36 $PY profile_fit.py take $g >> outputs/run_stage0.log 2>&1 & done; wait
WORKERS=60 $PY run_forecast.py profile_fits_stage0.jsonl > outputs/run_forecast_stage0.log 2>&1
for P in sus_after_1 sus_r2 sus_r3 p_symp_order2; do ( for g in 3 0 6 1 5 2 4; do TAKE=0.6 WORKERS=36 $PY profile_fit.py $P $g >> outputs/run_fit_$P.log 2>&1; done ) & done; wait
WORKERS=60 $PY run_forecast.py profile_fits_take0.6.jsonl > outputs/run_forecast_take0.6.log 2>&1
COST=$($PY - <<PYEOF
import json
r={round(json.loads(l)['take'],3):json.loads(l)['logp'] for l in open('outputs/profile_fits_stage0.jsonl')}
print(r[0.985]-r[0.6])
PYEOF
)
echo "take 0.6 cost vs 0.985: $COST" > outputs/cost.txt
if $PY -c "import sys; sys.exit(0 if float('$COST')>5 else 1)"; then
  for P in sus_after_1 sus_r2; do ( for g in 3 0 6 2 4; do TAKE=0.9 WORKERS=36 $PY profile_fit.py $P $g >> outputs/run_fit9_$P.log 2>&1; done ) & done; wait
  WORKERS=60 $PY run_forecast.py profile_fits_take0.9.jsonl > outputs/run_forecast_take0.9.log 2>&1
fi
echo done > outputs/drive_done.txt
