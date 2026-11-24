"""Exp 164: sweep base_beta at fixed immunity parameters, take 1; counterfactual VE measures by age (see README.md). Usage: python sweep.py  (env WORKERS, default 4)"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, pathlib, importlib.util, time
import numpy as np
import multiprocessing as mp
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; sys.path.insert(0, str(EXPS / '163_counterfactual_ve'))
import cf_ve as F
from ode_model import r0_ngm
s = importlib.util.spec_from_file_location('exp163_run', EXPS / '163_counterfactual_ve/run.py'); R = importlib.util.module_from_spec(s); sys.modules['exp163_run'] = R; s.loader.exec_module(R)
OUT = HERE / 'outputs'; OUT.mkdir(exist_ok=True)
DOSES = dict(india=[42.0, 70.0, 98.0], bangladesh=[70.0, 119.0], malawi=[42.0, 70.0])   # as exp163 primary scenarios
F.M_FIX = float(os.environ.get('MTAKE', 0.43)); TAG = os.environ.get('TAG', 'm043')   # take of maternally protected infants = M_FIX x per-dose take (1)
FINEW = [(m, m + 3) for m in range(0, 118)]   # sliding 3-month windows every month -> smooth VE-by-age curves
F.CUMT = tuple(range(1, 121))
MULT = np.unique(np.concatenate([np.exp(np.linspace(np.log(0.2), np.log(20.0), 13)), [1.0]]))


def pick():
    fits = [f for f in R.load_fits() if f[0] in ('india', 'bangladesh', 'malawi') and not f[1].startswith('hasso161')]
    keep = {}
    for site, g, sd, bp, spec in fits: keep.setdefault((site, g), []).append((site, g, sd, bp, spec))
    return [v[0] for v in keep.values()]      # one seed per (site, structure): the first loaded


def work(task):
    (site, g, sd, bp, spec), mult = task
    b = dict(bp); b['log_base_beta'] = bp['log_base_beta'] + np.log(mult)
    res = F.solve_arms(b, spec, site, 0.6, DOSES[site], take_override=1.0)
    rec = dict(site=site, group=g, seed=sd, mult=float(mult), beta=float(np.exp(b['log_base_beta'])))
    if not res['feasible'] or res['foi'] < 1e-5: return dict(rec, ok=False, foi=float(res.get('foi', 0.0)))
    p_ = F.make_params(b, *F.RATES[site]); r0 = float(r0_ngm(p_)); e = res['u']['ever']; med = float(np.interp(0.5, e, res['grid']) / F.MD) if e.max() >= 0.5 else float('nan')
    m = F.measures(res, windows=FINEW); g_ = res['grid']; ev = {a: float(np.interp(a * F.MD, g_, res['u']['ever'])) for a in (6, 12, 24, 36, 60)}
    return dict(rec, ok=True, R0=r0, median_age_first_inf_m=med, foi=res['foi'], mat=res['mat'], measures=m, ever_u=ev)


if __name__ == '__main__':
    t0 = time.time(); fits = pick(); print([(f[0], f[1], f[2]) for f in fits], flush=True)
    tasks = [(f, m) for f in fits for m in MULT]
    with mp.get_context('fork').Pool(int(os.environ.get('WORKERS', 4))) as pool: recs = pool.map(work, tasks, chunksize=1)
    with (OUT / f'sweep_{TAG}.jsonl').open('w') as f:
        for r in recs: f.write(json.dumps(r) + '\n')
    print(sum(r['ok'] for r in recs), 'ok of', len(recs), f'[{time.time() - t0:.0f}s]')
