#!/bin/bash
# wait until the exp119 shard sessions (bd119_*) exist and then end (after exp118 -> exp119 chain), then start the 4 exp120 shards
cd "$(dirname "$0")"
while ! tmux ls 2>/dev/null | grep -q "^bd119_"; do sleep 120; done
while tmux ls 2>/dev/null | grep -q "^bd119_"; do sleep 120; done
echo "exp119 finished at $(date); starting exp120" >> outputs/launch_after_119.log
for i in 0 1 2 3; do
  tmux new-session -d -s uk120_$i "WORKERS=40 $HOME/ukvenv/bin/python run.py $i 4 > outputs/run_shard$i.log 2>&1"
done
