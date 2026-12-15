#!/bin/bash
cd "$(dirname "$0")"
for M in 0.43 1.0; do SCHED=S3 PIN=A MFIX=$M TRAJS=fast,none SCEN=S3_A_m${M} WORKERS=10 python run.py > outputs/run_S3_A_m${M}.log 2>&1; done
echo done > outputs/drive_s3_done.txt
