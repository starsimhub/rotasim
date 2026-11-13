"""Exp 141 orchestrator: one shard, one fresh process per fit. Resumable. Usage: run.py <shard> <n_shards>"""
import os, pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
MODELS = ['infage', 'mono', 'agebinned', 'infnum']; SEEDS = [401, 402, 403]
TASKS = [(m, s) for s in SEEDS for m in MODELS]
if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    for i, (m, seed) in enumerate(TASKS):
        if i % n != shard: continue
        fp = HERE / 'outputs' / f'fits_bangladesh_{m}_provide.jsonl'
        if fp.exists() and any(r['seed'] == seed for r in map(json.loads, fp.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_one_fit.py'), m, str(seed)], env={**os.environ, 'HASSO_COUNTRY': 'bangladesh'}).returncode
        print(f'[bangladesh {m} provide] seed {seed} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Shard {shard} done.')
