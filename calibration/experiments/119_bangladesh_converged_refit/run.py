"""Exp 119 orchestrator: one shard of the Bangladesh refit grid, one fresh OS process per fit. Resumable.  Usage: run.py <shard> <n_shards>"""
import pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
MODELS = ['infnum', 'age_binned']; VARIANTS = ['pin', 'free']; SEEDS = [61, 62, 63]
TASKS = [(m, v, s) for s in SEEDS for v in VARIANTS for m in MODELS]

if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    for i, (m, v, s) in enumerate(TASKS):
        if i % n != shard: continue
        f = HERE / 'outputs' / f'fits_{m}_{v}.jsonl'
        if f.exists() and any(r['seed'] == s for r in map(json.loads, f.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_one_fit.py'), m, v, str(s)]).returncode
        print(f'[{m} {v}] seed {s} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Shard {shard} done.')
