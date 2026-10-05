"""Exp 85, single-seed worker. Identical to exp82/83 (joint natural-history
+ direct-VE fit, `take` FIXED at 0.6, 6-23m target age band) except the VE
target is Nair's 6-23m estimate (0.54, sigma=0.054 reusing exp61/77's
original sigma) -- isolates the VE-ESTIMATE variable alone, holding
take/age-band fixed at exp82/83's settings, for a clean comparison against
exp83's AK-TN-constrained fit. Uses exp61's own vaccine-extended
cohort_model.py (dose mechanism) unchanged. See README.md.

Run as its own OS process per seed (exp58's documented fd fix).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import sys, pathlib, time, signal, json, importlib.util
import numpy as np
from scipy.optimize import differential_evolution

HERE = pathlib.Path(__file__).resolve().parent
CALIB = HERE.parents[1]
EXP57 = HERE.parents[0] / '57_india_ode_direct_fit'
EXP61 = HERE.parents[0] / '61_india_ve_constrained_fit'
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(HERE.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(HERE.parents[0] / '55_india_age_structured_ode'))

_spec = importlib.util.spec_from_file_location("exp57_run", str(EXP57 / "run.py"))
exp57 = importlib.util.module_from_spec(_spec)
sys.modules["exp57_run"] = exp57
_spec.loader.exec_module(exp57)

# exp61's own vaccine-extended cohort_model.py (dose mechanism + cum_symp_curve),
# loaded under a distinct name -- same pattern exp61/70/74/75/77 all use.
_spec2 = importlib.util.spec_from_file_location("exp61_cohort_model", str(EXP61 / "cohort_model.py"))
cohort_model = importlib.util.module_from_spec(_spec2)
sys.modules["exp61_cohort_model"] = cohort_model
_spec2.loader.exec_module(cohort_model)

DOSE_AGES_DAYS = [42.0, 70.0, 98.0]  # Rotavac: 6, 10, 14 weeks
TAKE = 0.6                            # fixed, not a free parameter -- see README.md
VE_TARGET = 0.54                      # Nair's 6-23m estimate, per AK
VE_SIGMA = 0.054                      # reusing exp61/77's original Nair sigma (no wider CI given for this number)

SWITCH_AGE = 12.0
QUARTER_WIDTH = 3.0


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


def model_predict_binned_unvax(x):
    """Same as exp74/77's visit-binned natural-history predict, via exp61's
    vaccine-extended cohort_model.py (dose_ages_days=None -> reduces exactly
    to the unvaccinated natural-history model)."""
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
        sol_c = cohort_model.simulate_cohort(cp, max_age_months=40, n_eval=600)  # unvaccinated (default args)
        age_m, p0, p1, p2 = cohort_model.detected_count_distribution(sol_c)

        d1_at_cens = np.interp(exp57.CENS_AGES, age_m, p1)
        d2_at_cens = np.interp(exp57.CENS_AGES, age_m, p2)
        sum_d1plus = float((d1_at_cens + d2_at_cens).sum())
        sum_d2plus = float(d2_at_cens.sum())
        repeat_frac = sum_d2plus / sum_d1plus if sum_d1plus > 0 else 0.0
        return dict(ir_symp=ir_symp, repeat_frac=repeat_frac, age_m=age_m, p0=p0,
                    foi_eq=foi_eq, sigma=p.sigma, mat_mean_duration=p.mat_mean_duration,
                    p_symp_age=p_symp_age)
    except Exception:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)


def symp_rate_6_23m(cp, dose: bool):
    """Cumulative symptomatic infections from age 6mo to 24mo -- the 6-23m
    band AK's own TN estimate and the Nair 54% comparator both use (wider
    than exp61/77's 6-11m-only Nair target)."""
    sol = cohort_model.simulate_cohort(cp, max_age_months=26, n_eval=600,
                                        dose_ages_days=DOSE_AGES_DAYS if dose else None,
                                        coverage=1.0 if dose else 0.0, take=TAKE if dose else 0.0)
    age_m, cum_symp = cohort_model.cum_symp_curve(sol)
    c6 = np.interp(6.0, age_m, cum_symp)
    c24 = np.interp(24.0, age_m, cum_symp)
    return c24 - c6


def composite_logL_binned_with_ve(x):
    pred = model_predict_binned_unvax(x)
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
    nh_ll = ll

    cp = cohort_model.CohortParams(foi_eq=pred['foi_eq'], sigma=pred['sigma'],
                                    mat_mean_duration_days=pred['mat_mean_duration'],
                                    p_symp_age=pred['p_symp_age'])
    unvax = symp_rate_6_23m(cp, dose=False)
    vax = symp_rate_6_23m(cp, dose=True)
    ve_model = 1.0 - vax / unvax if unvax > 0 else float('nan')
    ve_ll = -0.5 * ((ve_model - VE_TARGET) / VE_SIGMA) ** 2 if np.isfinite(ve_model) else -1e6
    return nh_ll + ve_ll, nh_ll, ve_model


def neg_logL(x):
    r = composite_logL_binned_with_ve(x)
    if isinstance(r, tuple):
        return -r[0]
    return -r


OUT_DIR = HERE / 'outputs'
OUT_DIR.mkdir(exist_ok=True)

if __name__ == '__main__':
    seed = int(sys.argv[1])
    RUNS_FILE = OUT_DIR / 'seed_runs.jsonl'
    print(f"\n=== seed {seed} (VE-constrained take=0.6, 6-23m target=0.54+-0.054) ===")
    t0 = time.time()
    result = differential_evolution(neg_logL, exp57.BOUNDS, maxiter=60, popsize=15, tol=1e-6,
                                     seed=seed, workers=-1, updating='deferred', polish=True)
    dt = time.time() - t0
    joint_ll, nh_ll, ve_model = composite_logL_binned_with_ve(result.x)
    best_params = dict(zip(exp57.PARAM_NAMES, result.x))
    print(f"seed {seed}: joint logL={joint_ll:.2f}  nh_component={nh_ll:.2f}  ve_model={ve_model:.4f}  [{dt:.0f}s]")
    with RUNS_FILE.open('a') as f:
        f.write(json.dumps(dict(seed=seed, joint_logL=joint_ll, nh_logL=nh_ll, ve_model=ve_model,
                                 best_params=best_params, nit=int(result.nit), nfev=int(result.nfev),
                                 wall_s=dt)) + '\n')
    print(f"  appended to {RUNS_FILE.name}")
