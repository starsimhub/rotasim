#!/bin/bash
# start profile shards 2 and 3 once the m=0.70 refit sessions have finished (or immediately if load is low for a while)
while tmux ls 2>/dev/null | grep -q mfit070_; do sleep 60; done
for s in 2 3; do tmux new-session -d -s prof108_$s "WORKERS=40 ~/ukvenv/bin/python run.py $s 4 > run_shard$s.log 2>&1"; done
