"""Exp 125 orchestrator: one shard, one fresh OS process per fit. Resumable. Usage: run.py <shard> <n_shards>
Tasks: 4 generating structures x 2 datasets (expected, draw) x 4 fitted structures = 32 fits; expected datasets first."""
import os, pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
GENS = ['infage', 'agebinned', 'infnum', 'mono']; FITS = ['infage', 'mono', 'agebinned', 'infnum']; SEED = 201
TASKS = [(g, ds, m) for ds in ('expected', 'draw') for g in GENS for m in FITS]
if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    for i, (g, ds, m) in enumerate(TASKS):
        if i % n != shard: continue
        tag = f'{g}_{ds}'; fp = HERE / 'outputs' / f'fits_{tag}_fit-{m}.jsonl'
        if fp.exists() and fp.stat().st_size > 0: continue
        t0 = time.time()
        rc = subprocess.run([sys.executable, str(HERE / 'run_one_fit.py'), m, 'shape', str(SEED)],
                            env={**os.environ, 'HASSO_COUNTRY': 'malawi', 'SIM_CSV': str(HERE / f'sim_{g}_{ds}.csv'), 'SIM_TAG': tag}).returncode
        print(f'[data {tag}] fit {m} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'Shard {shard} done.')
