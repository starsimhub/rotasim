"""Exp 102 India worker. Usage: run_one_seed_india.py <anchor> <seed>   anchor in {tn, nair, chaud}
Reuses exp83's natural-history code UNCHANGED (imported as a module) and swaps in the maternal-track vaccine mechanism
with a fitted COURSE take T (13th parameter), independence across the three doses (42/70/98 d), m = 0.43.
T has a weak prior N(0.5, 0.25) and a floor set by the anchor's lower VE bound (take cannot be below the VE it must produce).
Anchors (complete-series VE; AK 2026-10-23):
  tn    : Rotavac, AK's TN estimate, 6-23 m: 0.355 +- 0.036
  nair  : Rotavac, Nair, 6-23 m: 0.54 +- 0.054
  chaud : Rotasiil, Chaudhary et al. 2026, two windows: 3.7-11 m 0.66 (43-80%, sigma 0.094); 12-23 m 0.35 (-5-60%, sigma 0.166)
Env: WORKERS (default 30), SMOKE=1 (tiny DE), OUT_OVERRIDE."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, pathlib, time, signal, json, importlib.util
import numpy as np
from scipy.optimize import differential_evolution

HERE = pathlib.Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import maternal_common as MC
import cohort_india_maternal as MI

_p = str(EXP / '83_india_ve_constrained_tn_regenerated' / 'run_one_seed.py')
sys.path.insert(0, str(pathlib.Path(_p).parent))
_spec = importlib.util.spec_from_file_location('exp83_base', _p)
base = importlib.util.module_from_spec(_spec); sys.modules['exp83_base'] = base; _spec.loader.exec_module(base)
exp57 = base.exp57

OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)
DOSES = [42.0, 70.0, 98.0]
M_FIX = 0.43
PRIOR_MEAN, PRIOR_SD = 0.5, 0.25
SHIM = MC.ShimDyn(MI.simulate_cohort, DOSES, m=M_FIX)
base.cohort_model.simulate_cohort = SHIM            # exp83's helpers call cohort_model.simulate_cohort at run time

LO_16WK = 16 * 7 / 30.4375                           # Chaudhary primary analysis: children >= 16 weeks
ANCHORS = {'tn': [(6.0, 24.0, 0.355, 0.036)],
           'nair': [(6.0, 24.0, 0.54, 0.054)],
           'chaud': [(LO_16WK, 12.0, 0.66, 0.094), (12.0, 24.0, 0.35, 0.166)]}


def t_floor(anchor):
    return float(np.clip(max(t - 1.96 * s for _, _, t, s in ANCHORS[anchor]), 0.10, 0.95))


def composite(x, anchor):
    """x = 12 exp57 parameters + course take T. -> (joint, nh_logL, [VE per window], T)"""
    T = float(x[-1]); SHIM.T = T
    pred = base.model_predict_binned_unvax(x[:-1])
    if pred is None:
        return -1e6, -1e6, [float('nan')], T
    ll = 0.0
    for b in exp57.IR_BINS:
        label = {'<6 m': '<6m', '6-11 m': '6-11m', '12-23 m': '12-23m'}[b]
        cases, PT = exp57.IR_DATA[b]
        lam = pred['ir_symp'][label] / 100.0 * PT
        if lam <= 0:
            return -1e6, -1e6, [float('nan')], T
        ll += cases * np.log(lam) - lam
    p_rep = min(max(pred['repeat_frac'], 1e-6), 1 - 1e-6)
    ll += exp57.REPEAT_OBS * np.log(p_rep) + (exp57.REPEAT_N - exp57.REPEAT_OBS) * np.log(1 - p_rep)
    age_m, p0 = pred['age_m'], pred['p0']
    for a, ev in exp57.FIRSTINF:
        if ev == 1:
            lo, hi = base.bin_edges_for_age(a)
            ll += np.log(max(np.interp(lo, age_m, p0) - np.interp(hi, age_m, p0), exp57.EPS))
        else:
            ll += np.log(max(np.interp(a, age_m, p0), exp57.EPS))
    nh_ll = float(ll)
    cp = base.cohort_model.CohortParams(foi_eq=pred['foi_eq'], sigma=pred['sigma'],
                                         mat_mean_duration_days=pred['mat_mean_duration'], p_symp_age=pred['p_symp_age'])
    try:
        au, cu = base.cohort_model.cum_symp_curve(base.cohort_model.simulate_cohort(cp, max_age_months=26, n_eval=600))
        av, cv = base.cohort_model.cum_symp_curve(base.cohort_model.simulate_cohort(
            cp, max_age_months=26, n_eval=600, dose_ages_days=DOSES, coverage=1.0, take=0.0))
    except ValueError:
        return -1e6, -1e6, [float('nan')], T
    ve_ll = 0.0; ves = []
    for lo, hi, tgt, sig in ANCHORS[anchor]:
        u = np.interp(hi, au, cu) - np.interp(lo, au, cu); v = np.interp(hi, av, cv) - np.interp(lo, av, cv)
        ve = 1 - v / u if u > 0 else float('nan'); ves.append(ve)
        ve_ll += -0.5 * ((ve - tgt) / sig) ** 2 if np.isfinite(ve) else -1e6
    prior_ll = -0.5 * ((T - PRIOR_MEAN) / PRIOR_SD) ** 2
    return nh_ll + ve_ll + prior_ll, nh_ll, ves, T


class _Neg:
    def __init__(self, anchor): self.anchor = anchor
    def __call__(self, x):
        old = signal.signal(signal.SIGALRM, base._alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, 2 * exp57.EVAL_TIMEOUT_S)
        try:
            return -composite(x, self.anchor)[0]
        except Exception:
            return 1e6
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0); signal.signal(signal.SIGALRM, old)


if __name__ == '__main__':
    anchor, seed = sys.argv[1], int(sys.argv[2])
    assert anchor in ANCHORS
    smoke = bool(os.environ.get('SMOKE'))
    bounds = list(exp57.BOUNDS) + [(t_floor(anchor), 0.99)]
    print(f"=== exp102 India {anchor} seed {seed}: T in [{t_floor(anchor):.2f}, 0.99], prior N({PRIOR_MEAN}, {PRIOR_SD}), m={M_FIX} ===", flush=True)
    t0 = time.time()
    res = differential_evolution(_Neg(anchor), bounds, maxiter=1 if smoke else 60, popsize=2 if smoke else 15, tol=1e-6, seed=seed,
                                 workers=2 if smoke else int(os.environ.get('WORKERS', 30)), updating='deferred', polish=not smoke)
    joint, nh, ves, T = composite(res.x, anchor)
    bp = dict(zip(list(exp57.PARAM_NAMES), res.x[:-1]))
    print(f"seed {seed}: joint={joint:.2f} nh={nh:.2f} VE={[round(v, 3) for v in ves]} T={T:.3f} [{time.time() - t0:.0f}s]", flush=True)
    with (OUT_DIR / f'seed_runs_india_{anchor}_m043.jsonl').open('a') as f:
        f.write(json.dumps(dict(anchor=anchor, seed=seed, joint_logL=joint, nh_logL=nh, ve=ves, course_take=T, m=M_FIX,
                                best_params=bp, nit=int(res.nit), nfev=int(res.nfev), wall_s=time.time() - t0)) + '\n')
