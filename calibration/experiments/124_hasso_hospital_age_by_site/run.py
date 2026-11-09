"""Exp 124 orchestrator: one shard, one fresh OS process per fit (country via env var). Resumable. Usage: run.py <shard> <n_shards>"""
import os, pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
COUNTRIES = ['bangladesh', 'india', 'malawi']; MODELS = ['infage', 'mono', 'agebinned', 'infnum']; SEEDS = [111, 112]
TASKS = [(c, m, 'shape', s) for s in SEEDS for c in COUNTRIES for m in MODELS]
if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    for i, (c, m, mode, seed) in enumerate(TASKS):
        if i % n != shard: continue
        fp = HERE / 'outputs' / f'fits_{c}_{m}_{mode}.jsonl'
        if fp.exists() and any(r['seed'] == seed for r in map(json.loads, fp.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_one_fit.py'), m, mode, str(seed)], env={**os.environ, 'HASSO_COUNTRY': c}).returncode
        print(f'[{c} {m} {mode}] seed {seed} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Shard {shard} done.')
