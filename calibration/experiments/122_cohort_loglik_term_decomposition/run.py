"""exp122 orchestrator: one shard, one fresh OS process per fit. Resumable. Usage: run.py <shard> <n_shards>"""
import pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
MODELS = ['infage', 'mono', 'agebinned', 'infnum']; SEEDS = [101, 102, 103]
TASKS = [(model, 'shape', seed) for seed in SEEDS for model in MODELS]
if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    for i, (model, mode, seed) in enumerate(TASKS):
        if i % n != shard: continue
        fp = HERE / 'outputs' / f'fits_{model}_{mode}.jsonl'
        if fp.exists() and any(r['seed'] == seed for r in map(json.loads, fp.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_one_fit.py'), model, mode, str(seed)]).returncode
        print(f'[{model} {mode}] seed {seed} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Shard {shard} done.')
