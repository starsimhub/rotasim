"""Exp 121 orchestrator: one shard of the grid, one fresh OS process per fit. Resumable. Usage: run.py <shard> <n_shards>"""
import pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
MODELS = ['infage', 'mono', 'agebinned', 'infnum']; SEEDS = [81, 82, 83]; VARIANTS = ['v2', 'v1']
TASKS = [(model, v, seed) for seed in SEEDS for v in VARIANTS for model in MODELS]

if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    for i, (model, v, seed) in enumerate(TASKS):
        if i % n != shard: continue
        f = HERE / 'outputs' / f'fits_{model}_{v}.jsonl'
        if f.exists() and any(r['seed'] == seed for r in map(json.loads, f.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_one_fit.py'), model, v, str(seed)]).returncode
        print(f'[{model} {v}] seed {seed} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Shard {shard} done.')
