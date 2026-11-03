#!/bin/bash
# exp116: 4 profile shards, wait for all to finish, then run exp117 impact on the resulting ridges (all on zebra, unattended)
cd "$(dirname "$0")"
for i in 0 1 2 3; do
  tmux new-session -d -s prof116_$i "WORKERS=40 $HOME/ukvenv/bin/python run.py $i 4 > outputs/run_shard$i.log 2>&1"
done
sleep 60
while tmux ls 2>/dev/null | grep -q "^prof116_"; do sleep 120; done
echo "exp116 finished at $(date); starting exp117" >> outputs/chain.log
cd ../117_malawi_impact_wide_beta
WORKERS=100 $HOME/ukvenv/bin/python run.py > outputs/run_exp117.log 2>&1
echo "exp117 finished at $(date) rc=$?" >> ../116_malawi_order2_profile_wide_beta/outputs/chain.log
