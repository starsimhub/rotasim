#!/bin/bash
# waits for the exp144 profile shards (tmux prof144_*) to finish, then starts exp146 (3 country shards) and exp147 (1 shard), 40 workers each (160 cores)
cd "$(dirname "$0")"; EXPS=$(cd .. && pwd)
while tmux ls 2>/dev/null | grep -q "^prof144_"; do sleep 60; done
echo "exp144 finished, launching 146/147 at $(date)" >> outputs/chain.log
for c in bangladesh india malawi; do
  tmux new-session -d -s lp146_$c "cd $EXPS/146_infnum_literature_priors_hasso && WORKERS=40 $HOME/ukvenv/bin/python run.py $c > outputs/run_$c.log 2>&1"
done
tmux new-session -d -s lp147 "cd $EXPS/147_infnum_literature_priors_cohort && WORKERS=40 $HOME/ukvenv/bin/python run.py > outputs/run_bangladesh_cohort.log 2>&1"
