#!/bin/bash
# waits for exp147 (tmux lp147) to finish, then runs exp148 with 40 workers
cd "$(dirname "$0")"
while tmux ls 2>/dev/null | grep -q "^lp147\|^prof144_\|^chain146"; do sleep 60; done
echo "launching 148 at $(date)" >> outputs/chain.log
tmux new-session -d -s lp148 "cd $(pwd) && WORKERS=40 $HOME/ukvenv/bin/python run.py > outputs/run_india_cohort.log 2>&1"
