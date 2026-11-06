#!/bin/bash
cd "$(dirname "$0")"
for i in 0 1 2 3; do
  tmux new-session -d -s exp122_$i "WORKERS=${WORKERS:-20} $HOME/ukvenv/bin/python run.py $i 4 > outputs/run_shard$i.log 2>&1"
done
