#!/bin/bash
# wait until all exp118 shards (tmux sessions dip118_*) have ended, then start the 4 exp119 shards
cd "$(dirname "$0")"
while tmux ls 2>/dev/null | grep -q "^dip118_"; do sleep 120; done
echo "exp118 finished at $(date); starting exp119" >> outputs/launch_after_118.log
for i in 0 1 2 3; do
  tmux new-session -d -s bd119_$i "WORKERS=40 $HOME/ukvenv/bin/python run.py $i 4 > outputs/run_shard$i.log 2>&1"
done
