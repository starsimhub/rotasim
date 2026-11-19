"""Exp 153 orchestrator: one (site, model); order = shared s1, sepfoi s1, shared s2, sepfoi s2 so partial results are comparable. Resumable. Usage: run.py <bangladesh|india> <infnum|agebinned> [seeds...]"""
import pathlib, subprocess, sys, time, json
HERE = pathlib.Path(__file__).resolve().parent
if __name__ == '__main__':
    site, model = sys.argv[1:3]; seeds = [int(s) for s in sys.argv[3:]] or [901, 902]
    for seed in seeds:
        for var in ('shared', 'sepfoi'):
            fp = HERE / 'outputs' / f'fits_{site}_{model}_{var}.jsonl'
            if fp.exists() and any(r['seed'] == seed for r in map(json.loads, fp.open())): continue
            t0 = time.time(); rc = subprocess.run([sys.executable, str(HERE / 'run_joint_fit.py'), site, model, var, str(seed)]).returncode
            print(f'[{site} {model} {var}] seed {seed} rc={rc} [{time.time() - t0:.0f}s]', flush=True)
    print(f'{site} {model} done.')
