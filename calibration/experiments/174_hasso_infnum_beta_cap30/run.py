"""Exp 174 orchestrator: the four exp172 fits that ended at the base_beta cap of 10, rerun with the cap at 30. Env: WORKERS (default 40)."""
import os, sys, subprocess, pathlib
HERE = pathlib.Path(__file__).resolve().parent
JOBS = [('malawi', 'wide', 1.0), ('india', 'wide', 1.0), ('india', 'tight', 3.0), ('bangladesh', 'tight', 3.0)]; SEED = 1741; procs = []
for site, v, div in JOBS:
    if (HERE / 'outputs' / f'fits_{site}_infnum_{v}.jsonl').exists(): continue
    env = {**os.environ, 'HASSO_COUNTRY': site, 'SIGMA_DIV': str(div), 'BETA_HI': '30.0', 'VARIANT': v, 'T_FIXED': '0.6', 'WORKERS': os.environ.get('WORKERS', '40')}
    if len(sys.argv) > 1 and sys.argv[1] == 'smoke': env.update(SMOKE='1', OUT_OVERRIDE=str(HERE / 'outputs/smoke'), WORKERS='2')
    args = [sys.executable, str(HERE / f'fit_{site}.py'), 'infnum'] + (['madhi3_its'] if site == 'malawi' else []) + [str(SEED)]
    procs.append((site, v, subprocess.Popen(args, env=env, stdout=open(HERE / 'outputs' / f'run_{site}_{v}.log', 'w'), stderr=subprocess.STDOUT))); print('started', site, v, flush=True)
for site, v, p in procs: print(site, v, 'rc', p.wait(), flush=True)
print('Done')
