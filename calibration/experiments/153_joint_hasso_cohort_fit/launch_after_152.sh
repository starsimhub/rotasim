#!/bin/bash
# waits for the exp152 tmux sessions (ab152_*) to finish, then starts four joint-fit sessions (site x model), 40 workers each
cd "$(dirname "$0")"; mkdir -p outputs
while tmux ls 2>/dev/null | grep -q "^ab152_"; do sleep 60; done
echo "exp152 finished, launching 153 at $(date)" >> outputs/chain.log
for site in bangladesh india; do for model in infnum agebinned; do
  tmux new-session -d -s jt153_${site}_${model} "cd $(pwd) && WORKERS=40 $HOME/ukvenv/bin/python run.py $site $model > outputs/run_${site}_${model}.log 2>&1"
done; done
