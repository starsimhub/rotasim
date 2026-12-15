#!/bin/bash
# Exp 179 driver: all schedule x pin x m runs, resumable (run.py skips finished fits)
cd "$(dirname "$0")"
for M in 0.43 1.0; do
  for CFG in "S0 B" "S1 A" "S1 B" "S2 A" "S2 B"; do
    set -- $CFG
    SCHED=$1 PIN=$2 MFIX=$M TRAJS=fast,none SCEN=${1}_${2}_m${M}_6mo BTIME=6mo WORKERS=${WORKERS:-10} python run.py > outputs/run_${1}_${2}_m${M}_6mo.log 2>&1
  done
done
echo ALL DONE > outputs/drive6_done.txt
