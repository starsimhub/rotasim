"""Exp 146 orchestrator: one country, seeds sequentially, one fresh process per fit. Resumable. Usage: run.py <country> [seeds...]"""
import os, pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
if __name__ == '__main__':
    c = sys.argv[1]; seeds = [int(s) for s in sys.argv[2:]] or [601, 602, 603]
    fp = HERE / 'outputs' / f'fits_{c}_infnum_litprior.jsonl'
    for seed in seeds:
        if fp.exists() and any(r['seed'] == seed for r in map(json.loads, fp.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_one_fit.py'), c, str(seed)]).returncode
        print(f'[{c} infnum litprior] seed {seed} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'{c} done.')
