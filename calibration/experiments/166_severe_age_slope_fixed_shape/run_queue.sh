#!/bin/bash
cd /home/akraay/rotasim/rotasim/calibration/experiments/166_severe_age_slope_fixed_shape
cat jobs.txt | xargs -P 6 -L 1 bash -c 'WORKERS=12 nice -n 19 /home/akraay/rotasim/rotasim/.venv/bin/python run_agefix_hasso.py $0 $1 $2 > outputs/run_$0_$1_$2.log 2>&1'
