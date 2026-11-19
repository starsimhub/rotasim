"""Exp 155 orchestrator: one structure, seeds sequentially, fresh process per fit. Resumable. Usage: run.py <infnum|agebinned> [seeds...]"""
import pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
if __name__ == '__main__':
    m = sys.argv[1]; seeds = [int(s) for s in sys.argv[2:]] or [1001, 1002, 1003]; fp = HERE / 'outputs' / f'fits_guatemala_{m}_litprior.jsonl'
    for seed in seeds:
        if fp.exists() and any(r['seed'] == seed for r in map(json.loads, fp.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_one_prior_fit.py'), m, str(seed)]).returncode
        print(f'[guatemala {m} litprior] seed {seed} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'{m} done.')
