"""Exp 175 orchestrator: Bangladesh tight and India tight Hasso infnum fits with base_beta capped at 100 (exp174 had 30). Env: WORKERS (default 60)."""
import os, sys, subprocess, pathlib
HERE = pathlib.Path(__file__).resolve().parent
JOBS = [('india', 'tight', 3.0), ('bangladesh', 'tight', 3.0)]; SEED = 1751; procs = []
for site, v, div in JOBS:
    if (HERE / 'outputs' / f'fits_{site}_infnum_{v}.jsonl').exists(): continue
    env = {**os.environ, 'HASSO_COUNTRY': site, 'SIGMA_DIV': str(div), 'BETA_HI': '100.0', 'VARIANT': v, 'T_FIXED': '0.6', 'WORKERS': os.environ.get('WORKERS', '60')}
    args = [sys.executable, str(HERE / f'fit_{site}.py'), 'infnum', str(SEED)]
    procs.append((site, v, subprocess.Popen(args, env=env, stdout=open(HERE / 'outputs' / f'run_{site}_{v}.log', 'w'), stderr=subprocess.STDOUT))); print('started', site, v, flush=True)
for site, v, p in procs: print(site, v, 'rc', p.wait(), flush=True)
print('Done')
