"""Exp 76, single-seed worker. Reuses exp75's neg_objective_pin_repeatfrac
(real IR-by-age + exp74's corrected survival likelihood + repeat_frac pin)
at the single real target (0.1385), varying only the DE seed -- checks
whether exp75's single-point finding (pinning repeat_frac to its real
value also brings Q25 close to its real value) is robust across seeds.

Run as its own OS process per seed (exp58's documented fd fix).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import sys, pathlib, time, json, importlib.util
import numpy as np
from scipy.optimize import differential_evolution

HERE = pathlib.Path(__file__).resolve().parent
EXP75 = HERE.parents[0] / '75_india_pareto_reverify_binned'
sys.path.insert(0, str(EXP75.parents[0] / '57_india_ode_direct_fit'))
sys.path.insert(0, str(EXP75.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(EXP75.parents[0] / '55_india_age_structured_ode'))
sys.path.insert(0, str(EXP75.parents[0] / '74_india_visit_binned_survival'))

_spec = importlib.util.spec_from_file_location('exp75_run_one_point', str(EXP75 / 'run_one_point.py'))
r75 = importlib.util.module_from_spec(_spec)
sys.modules['exp75_run_one_point'] = r75
_spec.loader.exec_module(r75)  # gives r75.w (exp74's run_one_seed module), r75.neg_objective_pin_repeatfrac, r75.q25_of

DE_WORKERS = int(os.environ.get('DE_WORKERS', '-1'))
TARGET_RF = round(r75.REAL_REPEAT, 4)  # 0.1385

OUT_DIR = HERE / 'outputs'
OUT_DIR.mkdir(exist_ok=True)
RUNS_FILE = OUT_DIR / 'seed_runs.jsonl'

if __name__ == '__main__':
    seed = int(sys.argv[1])
    print(f"\n=== seed {seed}, repeat_frac pinned to {TARGET_RF} ===")
    t0 = time.time()
    result = differential_evolution(r75.neg_objective_pin_repeatfrac, r75.w.exp57.BOUNDS, args=(TARGET_RF,),
                                     maxiter=60, popsize=15, tol=1e-6,
                                     seed=seed, workers=DE_WORKERS, updating='deferred', polish=True)
    dt = time.time() - t0
    pred = r75.w.model_predict_binned(result.x)
    best = dict(zip(r75.w.exp57.PARAM_NAMES, result.x))
    q25 = r75.q25_of(pred)
    row = dict(seed=seed, neg_obj=float(result.fun), nfev=result.nfev, wall_s=dt, best_params=best,
               achieved=dict(ir_symp=pred['ir_symp'], repeat_frac=pred['repeat_frac'], q25=q25))
    with RUNS_FILE.open('a') as f:
        f.write(json.dumps(row) + '\n')
    print(f"  achieved: <6m={pred['ir_symp']['<6m']:.3f}  6-11m={pred['ir_symp']['6-11m']:.3f}  "
          f"12-23m={pred['ir_symp']['12-23m']:.3f}  repeat_frac={pred['repeat_frac']:.3f}  "
          f"Q25={q25:.1f}mo  [{dt:.0f}s, nfev={result.nfev}]")
