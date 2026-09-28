"""Exp 71, single-seed worker. Same as exp58's run_one_seed.py (exp57's
ODE direct-fit, differential_evolution, 12 params) except the composite
log-likelihood's repeat_frac term uses a widened (design-effect-deflated)
effective sample size instead of the real n=65 -- see README.md.

Run as its own OS process per seed (exp58's documented fix for zebra's
open-file-descriptor exhaustion from repeated in-process Pool creation).
Imports exp57's run.py by explicit file path + sys.modules registration,
same reason as exp58/exp70: a bare `import run` can collide with another
file also named run.py already partway through import.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import sys, pathlib, time, json, importlib.util, signal
import numpy as np
from scipy.optimize import differential_evolution

HERE = pathlib.Path(__file__).resolve().parent
CALIB = HERE.parents[1]
EXP57 = HERE.parents[0] / '57_india_ode_direct_fit'
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(HERE.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(HERE.parents[0] / '55_india_age_structured_ode'))
sys.path.insert(0, str(EXP57))

_spec = importlib.util.spec_from_file_location("exp57_run", str(EXP57 / "run.py"))
exp57 = importlib.util.module_from_spec(_spec)
sys.modules["exp57_run"] = exp57
_spec.loader.exec_module(exp57)

OUT_DIR = HERE / 'outputs'
OUT_DIR.mkdir(exist_ok=True)
RUNS_FILE = OUT_DIR / 'seed_runs.jsonl'

DEFF = 9.0
REPEAT_N_EFF = exp57.REPEAT_N / DEFF
REPEAT_OBS_EFF = exp57.REPEAT_OBS / DEFF


def _alarm_handler(signum, frame):
    raise exp57._EvalTimeout(f"model_predict exceeded {exp57.EVAL_TIMEOUT_S}s")


def composite_logL_wide(x):
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, exp57.EVAL_TIMEOUT_S)
    try:
        pred = exp57.model_predict(x)
    except Exception:
        return -1e6
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)
    ll = 0.0
    for b in exp57.IR_BINS:
        label = {'<6 m': '<6m', '6-11 m': '6-11m', '12-23 m': '12-23m'}[b]
        cases, PT = exp57.IR_DATA[b]
        lam = pred['ir_symp'][label] / 100.0 * PT
        if lam <= 0:
            return -1e6
        ll += cases * np.log(lam) - lam
    # widened repeat_frac term: same point estimate (9/65), deff-inflated SE
    p_rep = min(max(pred['repeat_frac'], 1e-6), 1 - 1e-6)
    ll += REPEAT_OBS_EFF * np.log(p_rep) + (REPEAT_N_EFF - REPEAT_OBS_EFF) * np.log(1 - p_rep)
    S = pred['S']
    for a, ev in exp57.FIRSTINF:
        m = int(min(np.floor(a), 35))
        if ev == 1:
            ll += np.log(max(S[m] - S[m + 1], exp57.EPS))
        else:
            c = int(min(np.ceil(a), 36))
            ll += np.log(max(S[c], exp57.EPS))
    return float(ll)


def neg_logL_wide(x):
    return -composite_logL_wide(x)


if __name__ == '__main__':
    seed = int(sys.argv[1])
    print(f"\n=== seed {seed} (DEFF={DEFF}, repeat_frac eff n={REPEAT_N_EFF:.2f}) ===")
    t0 = time.time()
    result = differential_evolution(
        neg_logL_wide, exp57.BOUNDS, maxiter=60, popsize=15, tol=1e-6,
        seed=seed, workers=-1, updating='deferred', polish=True,
    )
    dt = time.time() - t0
    best_logL = -result.fun
    best_params = dict(zip(exp57.PARAM_NAMES, result.x))
    pred = exp57.model_predict(result.x)
    below = np.where(pred['S'] <= 0.75)[0]
    q25 = float(exp57.GRID[below[0]]) if len(below) else float('nan')
    print(f"seed {seed}: best logL={best_logL:.2f}  nit={result.nit}  nfev={result.nfev}  [{dt:.0f}s]")
    print(f"  achieved: <6m={pred['ir_symp']['<6m']:.3f}  6-11m={pred['ir_symp']['6-11m']:.3f}  "
          f"12-23m={pred['ir_symp']['12-23m']:.3f}  repeat_frac={pred['repeat_frac']:.3f}  Q25={q25:.1f}mo")

    with RUNS_FILE.open('a') as f:
        f.write(json.dumps(dict(seed=seed, best_logL=best_logL, best_params=best_params,
                                 nit=int(result.nit), nfev=int(result.nfev), wall_s=dt,
                                 achieved=dict(ir_symp=pred['ir_symp'], repeat_frac=pred['repeat_frac'], q25=q25))) + '\n')
