"""Exp 159 orchestrator (exp156 with widened bounds): one (structure, prior flag), seeds sequentially, fresh process per fit. Resumable. Usage: run.py <infnum|agebinned> <prior|noprior> [seeds...]"""
import pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
if __name__ == '__main__':
    m, pr = sys.argv[1:3]; seeds = [int(s) for s in sys.argv[3:]] or [1781, 1782]; fp = HERE / 'outputs' / f'fits_mexico_{m}_{pr}.jsonl'
    for seed in seeds:
        if fp.exists() and any(r['seed'] == seed for r in map(json.loads, fp.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_one_fit.py'), m, pr, str(seed)]).returncode
        print(f'[mexico {m} {pr}] seed {seed} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'{m} {pr} done.')
