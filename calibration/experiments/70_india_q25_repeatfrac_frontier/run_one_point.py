"""Runs ONE grid point (one differential_evolution call) as a standalone OS
process, invoked by run.py via subprocess per point -- avoids exp58's
documented open-file-descriptor exhaustion from looping multiple DE(workers=N)
calls inside one long-lived process. Appends its single result line to the
target raw JSONL file.

Usage: python3 run_one_point.py <sweep_name: q25|repeatfrac> <target: float>
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import sys, json, time
import numpy as np
from scipy.optimize import differential_evolution
import run as shared  # this file's own module (run.py) -- objective fns + shared setup

if __name__ == '__main__':
    sweep_name, target = sys.argv[1], float(sys.argv[2])
    objective_fn = shared.neg_objective_pinQ25 if sweep_name == 'q25' else shared.neg_objective_pinRepeat
    raw_path = shared.OUT_DIR / (f'{sweep_name}_raw.jsonl')

    t0 = time.time()
    result = differential_evolution(objective_fn, shared.base.BOUNDS, args=(target,),
                                     maxiter=60, popsize=15, tol=1e-6,
                                     seed=20260925, workers=shared.DE_WORKERS,
                                     updating='deferred', polish=True)
    pred = shared.model_predict_safe(result.x)
    best = dict(zip(shared.base.PARAM_NAMES, result.x))
    row = dict(target=target, neg_obj=float(result.fun), nfev=result.nfev, wall_s=time.time() - t0,
               best_params=best, achieved=dict(ir_symp=pred['ir_symp'], repeat_frac=pred['repeat_frac']))
    row['achieved'].update(shared.achieved_q25_median(pred['S']))
    with raw_path.open('a') as f:
        f.write(json.dumps(row) + '\n')
    print(f"  achieved: <6m={pred['ir_symp']['<6m']:.3f}  6-11m={pred['ir_symp']['6-11m']:.3f}  "
          f"12-23m={pred['ir_symp']['12-23m']:.3f}  repeat_frac={pred['repeat_frac']:.3f}  "
          f"Q25={row['achieved']['q25']:.1f}mo  [{time.time()-t0:.0f}s, nfev={result.nfev}]")
