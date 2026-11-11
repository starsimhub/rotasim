"""Exp 127 orchestrator: one shard, one fresh process per fit. Resumable. Usage: run.py <shard> <n_shards>"""
import os, pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
MODELS = ['infage', 'mono', 'agebinned', 'infnum']; SEEDS = [211, 212]
TASKS = [(m, 'its', s) for s in SEEDS for m in MODELS]
if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    for i, (m, mode, seed) in enumerate(TASKS):
        if i % n != shard: continue
        fp = HERE / 'outputs' / f'fits_malawi_{m}_{mode}.jsonl'
        if fp.exists() and any(r['seed'] == seed for r in map(json.loads, fp.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_one_fit.py'), m, mode, str(seed)], env={**os.environ, 'HASSO_COUNTRY': 'malawi'}).returncode
        print(f'[malawi {m} {mode}] seed {seed} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Shard {shard} done.')
