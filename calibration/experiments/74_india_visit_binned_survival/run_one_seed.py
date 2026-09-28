"""Exp 74, single-seed worker. Same 12-parameter ODE+cohort fit as
exp58/71, except the survival-curve likelihood term scores each detected
event against the REAL visit-interval width (1 month before age 12, 3
months/quarterly after) instead of always a 1-month bin -- see README.md.

Run as its own OS process per seed (exp58's documented open-file-
descriptor fix). Imports exp57's run.py by explicit file path +
sys.modules registration (exp58/70/71's established fix for the
same-name-as-this-file module collision).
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

import cohort_model

OUT_DIR = HERE / 'outputs'
OUT_DIR.mkdir(exist_ok=True)
RUNS_FILE = OUT_DIR / 'seed_runs.jsonl'

DE_WORKERS = int(os.environ.get('DE_WORKERS', '-1'))
SWITCH_AGE = 12.0
QUARTER_WIDTH = 3.0  # months; real MAL-ED quarterly stool-collection interval


def bin_edges_for_age(a):
    if a < SWITCH_AGE:
        lo = np.floor(a); hi = lo + 1.0
    else:
        k = np.floor((a - SWITCH_AGE) / QUARTER_WIDTH)
        lo = SWITCH_AGE + k * QUARTER_WIDTH
        hi = lo + QUARTER_WIDTH
    return lo, hi


def _alarm_handler(signum, frame):
    raise exp57._EvalTimeout(f"model_predict exceeded {exp57.EVAL_TIMEOUT_S}s")


def model_predict_binned(x):
    """Duplicates exp57.model_predict's body (same IR-by-age and
    repeat_frac calcs, unchanged) but ALSO returns the raw (age_m, p0)
    cohort-ODE solution for precise continuous interpolation in the
    corrected survival likelihood, instead of only the monthly-GRID-
    snapped S."""
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, exp57.EVAL_TIMEOUT_S)
    try:
        p, p_symp_age = exp57.params_from_vec(x)
        sol_age = exp57.simulate_age(p, n_agents=40_000, years=60, n_eval=400)
        Y = sol_age.y[:, -1].reshape(exp57.N_AGE_BINS, exp57.N_STATE)
        N_total = Y.sum()
        IS_total = Y[:, exp57.IDX_IS].sum(); IA_total = Y[:, exp57.IDX_IA].sum()
        foi_eq = exp57.N_CONTACTS * p.base_beta * (IS_total + 0.1 * IA_total) / N_total

        age_bin_labels = ['<6m', '6-11m', '12-23m', '24-35m']
        ir_symp = {}
        for a, label in enumerate(age_bin_labels):
            y = Y[a]; n_a = y.sum()
            s_weighted = float((p.sigma * y[exp57.IDX_S]).sum())
            incidence_per_day = foi_eq * s_weighted / n_a
            ps = (p_symp_age['<6m'] if label == '<6m' else
                  p_symp_age['6-11m'] if label == '6-11m' else p_symp_age['12plus'])
            ir_symp[label] = incidence_per_day * (365.25 / 12.0) * 100 * ps * exp57.DET_SYMP

        cp = cohort_model.CohortParams(foi_eq=foi_eq, sigma=p.sigma,
                                        mat_mean_duration_days=p.mat_mean_duration,
                                        p_symp_age=p_symp_age)
        sol_c = cohort_model.simulate_cohort(cp, max_age_months=40, n_eval=600)
        age_m, p0, p1, p2 = cohort_model.detected_count_distribution(sol_c)

        d1_at_cens = np.interp(exp57.CENS_AGES, age_m, p1)
        d2_at_cens = np.interp(exp57.CENS_AGES, age_m, p2)
        sum_d1plus = float((d1_at_cens + d2_at_cens).sum())
        sum_d2plus = float(d2_at_cens.sum())
        repeat_frac = sum_d2plus / sum_d1plus if sum_d1plus > 0 else 0.0
        return dict(ir_symp=ir_symp, repeat_frac=repeat_frac, age_m=age_m, p0=p0)
    except Exception:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)


def composite_logL_binned(x):
    pred = model_predict_binned(x)
    if pred is None:
        return -1e6
    ll = 0.0
    for b in exp57.IR_BINS:
        label = {'<6 m': '<6m', '6-11 m': '6-11m', '12-23 m': '12-23m'}[b]
        cases, PT = exp57.IR_DATA[b]
        lam = pred['ir_symp'][label] / 100.0 * PT
        if lam <= 0:
            return -1e6
        ll += cases * np.log(lam) - lam
    p_rep = min(max(pred['repeat_frac'], 1e-6), 1 - 1e-6)
    ll += exp57.REPEAT_OBS * np.log(p_rep) + (exp57.REPEAT_N - exp57.REPEAT_OBS) * np.log(1 - p_rep)

    age_m, p0 = pred['age_m'], pred['p0']
    for a, ev in exp57.FIRSTINF:
        if ev == 1:
            lo, hi = bin_edges_for_age(a)
            s_lo = np.interp(lo, age_m, p0); s_hi = np.interp(hi, age_m, p0)
            ll += np.log(max(s_lo - s_hi, exp57.EPS))
        else:
            s_a = np.interp(a, age_m, p0)
            ll += np.log(max(s_a, exp57.EPS))
    return float(ll)


def neg_logL_binned(x):
    return -composite_logL_binned(x)


if __name__ == '__main__':
    seed = int(sys.argv[1])
    print(f"\n=== seed {seed} (visit-binned survival likelihood) ===")
    t0 = time.time()
    result = differential_evolution(
        neg_logL_binned, exp57.BOUNDS, maxiter=60, popsize=15, tol=1e-6,
        seed=seed, workers=DE_WORKERS, updating='deferred', polish=True,
    )
    dt = time.time() - t0
    best_logL = -result.fun
    best_params = dict(zip(exp57.PARAM_NAMES, result.x))
    pred = model_predict_binned(result.x)
    q25 = float(np.interp(0.75, pred['p0'][::-1], pred['age_m'][::-1])) if pred['p0'].min() <= 0.75 else float('nan')
    print(f"seed {seed}: best logL={best_logL:.2f}  nit={result.nit}  nfev={result.nfev}  [{dt:.0f}s]")
    print(f"  achieved: <6m={pred['ir_symp']['<6m']:.3f}  6-11m={pred['ir_symp']['6-11m']:.3f}  "
          f"12-23m={pred['ir_symp']['12-23m']:.3f}  repeat_frac={pred['repeat_frac']:.3f}  Q25={q25:.1f}mo")

    with RUNS_FILE.open('a') as f:
        f.write(json.dumps(dict(seed=seed, best_logL=best_logL, best_params=best_params,
                                 nit=int(result.nit), nfev=int(result.nfev), wall_s=dt,
                                 achieved=dict(ir_symp=pred['ir_symp'], repeat_frac=pred['repeat_frac'], q25=q25))) + '\n')
