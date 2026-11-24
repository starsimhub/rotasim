#!/bin/bash
cd /home/akraay/rotasim/rotasim/calibration/experiments/161_hasso_fixed_natural_history
cat jobs.txt | xargs -P 6 -L 1 bash -c 'WORKERS=16 nice -n 19 /home/akraay/rotasim/rotasim/.venv/bin/python run_fixed_hasso.py $0 $1 $2 > outputs/run_$0_$1_$2.log 2>&1'
