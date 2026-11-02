#!/bin/bash
# wait until all exp112 shards (tmux sessions cmp112_*) have ended, then start the 4 exp113 shards
while tmux ls 2>/dev/null | grep -q "^cmp112_"; do sleep 120; done
echo "exp112 finished at $(date); starting exp113" >> outputs/launch_after_112.log
for i in 0 1 2 3; do
  tmux new-session -d -s prof113_$i "WORKERS=40 $HOME/ukvenv/bin/python run.py $i 4 > outputs/run_shard$i.log 2>&1"
done
