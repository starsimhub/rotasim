#!/bin/bash
cd /home/akraay/rotasim/rotasim/calibration/experiments/162_severe_layer_fixed_natural_history
cat jobs.txt | xargs -P 12 -L 1 bash -c 'WORKERS=12 nice -n 19 /home/akraay/rotasim/rotasim/.venv/bin/python run_severe_hasso.py $0 $1 $2 > outputs/run_$0_$1_$2.log 2>&1'
