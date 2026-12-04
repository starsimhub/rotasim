"""Exp 172 orchestrator: six infnum fits (3 sites x variants wide / tight), launched concurrently, each with WORKERS processes. Usage: run.py [smoke]. Env: WORKERS (default 26), PY."""
import os, sys, subprocess, pathlib
HERE = pathlib.Path(__file__).resolve().parent
SITES = ['malawi', 'india', 'bangladesh']; VAR = dict(wide=1.0, tight=3.0); SEED = 1721
smoke = len(sys.argv) > 1 and sys.argv[1] == 'smoke'; procs = []
for site in SITES:
    for v, div in VAR.items():
        if smoke and v != 'tight': continue
        fp = HERE / 'outputs' / f'fits_{site}_infnum_{v}.jsonl'
        if fp.exists() and not smoke: continue
        env = {**os.environ, 'HASSO_COUNTRY': site, 'SIGMA_DIV': str(div), 'BETA_HI': '10.0', 'VARIANT': v, 'T_FIXED': '0.6', 'WORKERS': os.environ.get('WORKERS', '26')}
        if smoke: env.update(SMOKE='1', OUT_OVERRIDE=str(HERE / 'outputs/smoke'), WORKERS='2')
        args = [sys.executable, str(HERE / f'fit_{site}.py'), 'infnum'] + (['madhi3_its'] if site == 'malawi' else []) + [str(SEED)]
        log = open(HERE / 'outputs' / f'run_{site}_{v}{"_smoke" if smoke else ""}.log', 'w')
        procs.append((site, v, subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)))
        print('started', site, v, flush=True)
for site, v, p in procs: print(site, v, 'rc', p.wait(), flush=True)
print('Done')
