#!/bin/bash
# wait for the exp122 and exp123 shard sessions to end, then start the 4 exp124 shards at 40 workers each
cd "$(dirname "$0")"
while tmux ls 2>/dev/null | grep -q "^exp12[23]_"; do sleep 120; done
echo "exp122/123 finished at $(date); starting exp124" >> outputs/launch_after_122_123.log
for i in 0 1 2 3; do
  tmux new-session -d -s hasso124_$i "WORKERS=40 $HOME/ukvenv/bin/python run.py $i 4 > outputs/run_shard$i.log 2>&1"
done
