"""Exp 75, single-grid-point worker. Re-verifies exp69 (<6m-pin sweep) and
exp70 Sweep B (repeat_frac-pin sweep) using exp74's CORRECTED visit-binned
survival likelihood as the "real, kept" term throughout, instead of the
old 1-month-everywhere version those experiments originally used.

Run as its own OS process per grid point from the start (exp58/69's
documented open-file-descriptor fix -- no need to rediscover it this time).

Usage: python3 run_one_point.py <sweep: m6|repeatfrac> <target: float>
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import sys, pathlib, json, time, importlib.util
import numpy as np
from scipy.optimize import differential_evolution

HERE = pathlib.Path(__file__).resolve().parent
EXP74 = HERE.parents[0] / '74_india_visit_binned_survival'
sys.path.insert(0, str(EXP74.parents[0] / '57_india_ode_direct_fit'))
sys.path.insert(0, str(EXP74.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(EXP74.parents[0] / '55_india_age_structured_ode'))

_spec = importlib.util.spec_from_file_location('exp74_run_one_seed', str(EXP74 / 'run_one_seed.py'))
w = importlib.util.module_from_spec(_spec)
sys.modules['exp74_run_one_seed'] = w
_spec.loader.exec_module(w)  # gives w.exp57, w.cohort_model, w.model_predict_binned, w.bin_edges_for_age

DE_WORKERS = int(os.environ.get('DE_WORKERS', '-1'))
LAM_PIN = 3000.0

REAL_M6 = w.exp57.IR_DATA['<6 m'][0] / w.exp57.IR_DATA['<6 m'][1] * 100
REAL_REPEAT = w.exp57.REPEAT_OBS / w.exp57.REPEAT_N
M6_GRID = [0.10, 0.20, 0.30, round(REAL_M6, 3), 0.50, 0.65, 0.80, 1.00, 1.30]
REPEAT_GRID = [0.03, 0.06, 0.09, round(REAL_REPEAT, 4), 0.18, 0.22, 0.28, 0.35, 0.45]


def survival_ll_binned(pred):
    age_m, p0 = pred['age_m'], pred['p0']
    ll = 0.0
    for a, ev in w.exp57.FIRSTINF:
        if ev == 1:
            lo, hi = w.bin_edges_for_age(a)
            s_lo = np.interp(lo, age_m, p0); s_hi = np.interp(hi, age_m, p0)
            ll += np.log(max(s_lo - s_hi, w.exp57.EPS))
        else:
            s_a = np.interp(a, age_m, p0)
            ll += np.log(max(s_a, w.exp57.EPS))
    return ll


def neg_objective_pin_m6(x, target_m6):
    pred = w.model_predict_binned(x)
    if pred is None:
        return 1e6
    ll = 0.0
    for b, label in [('6-11 m', '6-11m'), ('12-23 m', '12-23m')]:
        cases, PT = w.exp57.IR_DATA[b]
        lam = pred['ir_symp'][label] / 100.0 * PT
        if lam <= 0:
            return 1e6
        ll += cases * np.log(lam) - lam
    p_rep = min(max(pred['repeat_frac'], 1e-6), 1 - 1e-6)
    ll += w.exp57.REPEAT_OBS * np.log(p_rep) + (w.exp57.REPEAT_N - w.exp57.REPEAT_OBS) * np.log(1 - p_rep)
    ll += survival_ll_binned(pred)
    pin_penalty = LAM_PIN * (pred['ir_symp']['<6m'] - target_m6) ** 2
    return -ll + pin_penalty


def neg_objective_pin_repeatfrac(x, target_rf):
    pred = w.model_predict_binned(x)
    if pred is None:
        return 1e6
    ll = 0.0
    for b, label in [('<6 m', '<6m'), ('6-11 m', '6-11m'), ('12-23 m', '12-23m')]:
        cases, PT = w.exp57.IR_DATA[b]
        lam = pred['ir_symp'][label] / 100.0 * PT
        if lam <= 0:
            return 1e6
        ll += cases * np.log(lam) - lam
    ll += survival_ll_binned(pred)
    pin_penalty = LAM_PIN * (pred['repeat_frac'] - target_rf) ** 2
    return -ll + pin_penalty


def q25_of(pred):
    p0 = pred['p0']
    if p0.min() > 0.75:
        return float('nan')
    return float(np.interp(0.75, p0[::-1], pred['age_m'][::-1]))


if __name__ == '__main__':
    sweep, target = sys.argv[1], float(sys.argv[2])
    objective_fn = neg_objective_pin_m6 if sweep == 'm6' else neg_objective_pin_repeatfrac
    raw_path = HERE / 'outputs' / f'{sweep}_raw.jsonl'

    t0 = time.time()
    result = differential_evolution(objective_fn, w.exp57.BOUNDS, args=(target,),
                                     maxiter=60, popsize=15, tol=1e-6,
                                     seed=20260929, workers=DE_WORKERS, updating='deferred', polish=True)
    pred = w.model_predict_binned(result.x)
    best = dict(zip(w.exp57.PARAM_NAMES, result.x))
    row = dict(target=target, neg_obj=float(result.fun), nfev=result.nfev, wall_s=time.time() - t0,
               best_params=best, achieved=dict(ir_symp=pred['ir_symp'], repeat_frac=pred['repeat_frac'],
                                                q25=q25_of(pred)))
    with raw_path.open('a') as f:
        f.write(json.dumps(row) + '\n')
    print(f"  [{sweep}={target}] achieved: <6m={pred['ir_symp']['<6m']:.3f}  6-11m={pred['ir_symp']['6-11m']:.3f}  "
          f"12-23m={pred['ir_symp']['12-23m']:.3f}  repeat_frac={pred['repeat_frac']:.3f}  "
          f"Q25={row['achieved']['q25']:.1f}mo  [{time.time()-t0:.0f}s, nfev={result.nfev}]")
