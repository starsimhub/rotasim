"""Exp 114 orchestrator: one shard of the model-comparison grid, one fresh OS process per fit. Resumable.
Usage: run.py <shard> <n_shards>  (tasks interleaved by index so every shard has a mix of models/modes)"""
import pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
MODELS = ['infage', 'mono', 'agebinned', 'infnum']; SEEDS = [31, 32, 33]; MODES = ['ve', 'shape']
TASKS = [(model, mode, seed) for seed in SEEDS for mode in MODES for model in MODELS]

if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    for i, (model, mode, seed) in enumerate(TASKS):
        if i % n != shard: continue
        f = HERE / 'outputs' / f'fits_{model}_{mode}.jsonl'
        if f.exists() and any(r['seed'] == seed for r in map(json.loads, f.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_one_fit.py'), model, mode, str(seed)]).returncode
        print(f'[{model} {mode}] seed {seed} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Shard {shard} done.')
