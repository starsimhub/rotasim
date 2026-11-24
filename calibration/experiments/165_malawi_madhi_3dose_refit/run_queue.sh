#!/bin/bash
cd /home/akraay/rotasim/rotasim/calibration/experiments/165_malawi_madhi_3dose_refit
cat jobs.txt | xargs -P 8 -L 1 bash -c 'HASSO_COUNTRY=malawi WORKERS=12 nice -n 19 /home/akraay/rotasim/rotasim/.venv/bin/python run_one_fit.py $0 $1 $2 > outputs/run_$0_$1_$2.log 2>&1'
