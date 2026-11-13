"""Exp 144 orchestrator: one shard of the profile grid, one fresh OS process per fit. Resumable.
Usage: run.py <shard> <n_shards>  (tasks interleaved by index so each shard has a mix of modes/values)"""
import pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
R2 = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]; SEEDS = [51, 52]; MODES = ['ve']
TASKS = [(mode, r2, seed) for mode in MODES for r2 in R2 for seed in SEEDS]

if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    for i, (mode, r2, seed) in enumerate(TASKS):
        if i % n != shard: continue
        f = HERE / 'outputs' / f'profile_{mode}.jsonl'
        if f.exists() and any((r['sus_r3'], r['seed']) == (r2, seed) for r in map(json.loads, f.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_one_profile.py'), mode, str(r2), str(seed)]).returncode
        print(f'[{mode} sus_r3={r2}] seed {seed} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Shard {shard} done.')
