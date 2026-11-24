"""Exp 160 orchestrator: one (structure, variant), seeds sequentially, fresh process per fit. Resumable. Usage: run.py <infnum|agebinned> <sigmat|all> [seeds...]"""
import pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
if __name__ == '__main__':
    m, v = sys.argv[1:3]; seeds = [int(s) for s in sys.argv[3:]] or [1301, 1302, 1303]; fp = HERE / 'outputs' / f'fits_fixed_{m}_{v}.jsonl'
    for seed in seeds:
        if fp.exists() and any(r['seed'] == seed for r in map(json.loads, fp.open())): continue
        t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_fixed_fit.py'), m, v, str(seed)]).returncode
        print(f'[mexico {m} {v}] seed {seed} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'{m} {v} done.')
