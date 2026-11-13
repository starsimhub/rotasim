"""Exp 147 orchestrator: seeds sequentially, one fresh process per fit. Resumable. Usage: run.py [seeds...]"""
import os, pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
if __name__ == '__main__':
    seeds = [int(s) for s in sys.argv[1:]] or [701, 702, 703]; fp = HERE / 'outputs' / 'fits_bangladesh_cohort_infnum_litprior.jsonl'
    for seed in seeds:
        if fp.exists() and any(r['seed'] == seed for r in map(json.loads, fp.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_one_fit.py'), str(seed)]).returncode
        print(f'[bangladesh cohort infnum litprior] seed {seed} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print('done.')
