"""Exp 89, single-seed worker -- Bangladesh age_binned ODE direct-fit,
IDENTICAL to exp64 except the survival-curve likelihood term scores each
detected first-infection event against the REAL visit-interval width (1
month before age 12, 3 months/quarterly after) instead of always a
1-month bin -- India's exp74 correction, ported here (never applied to
Bangladesh's original exp64/65). See README.md.
"""
import sys, pathlib, time, signal, json
import numpy as np, pandas as pd
from scipy.optimize import differential_evolution

HERE = pathlib.Path(__file__).resolve().parent
CALIB = HERE.parents[1]
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(HERE.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(HERE.parents[0] / '55_india_age_structured_ode'))
sys.path.insert(0, str(HERE))
from ode_model import ODEParams, sigma_from_params
from ode_model_age import simulate_age, N_CONTACTS, IDX_S, IDX_IS, IDX_IA, N_STATE, N_AGE_BINS
from cohort_model_age_binned import CohortParams, simulate_cohort, detected_count_distribution
import process_incidence_maled as P

OUT_DIR = HERE / 'outputs'
FIG_DIR = HERE / 'figures'
OUT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(exist_ok=True)

SITE = 'bangladesh'
BIRTH_RATE, DEATH_RATE = 19, 6   # SITE_DEMOGRAPHICS['bangladesh'] in calibrate_maled.py
IR_BINS = ['<6 m', '6-11 m', '12-23 m']
GRID = np.arange(0, 37)
EPS = 1e-9

_t = P.load_targets(SITE)
_ir = _t['ir_by_age']
IR_DATA = {b: (int(_ir.loc[b, 'cases']), float(_ir.loc[b, 'PT'])) for b in IR_BINS}
_rf = _t['repeat_frac']
REPEAT_N = int(_rf['n']); REPEAT_OBS = int(round(_rf['frac'] * REPEAT_N))
_fi = pd.read_csv(CALIB / 'maled_data' / f'first_infection_{SITE}.csv')
FIRSTINF = _fi[['age_event_months', 'event_observed']].dropna().values
CENS_AGES = _fi.loc[(_fi['event_observed'] == 0) & (_fi['age_event_months'] > 0),
                     'age_event_months'].astype(float).tolist()
print(f"[{SITE}] Targets: IR={IR_DATA}, repeat={REPEAT_OBS}/{REPEAT_N}, n_firstinf={len(FIRSTINF)}, "
      f"n_censoring_ages={len(CENS_AGES)}")

PARAM_NAMES = ['log_base_beta', 'sus_after_1', 'sus_r2', 'sus_r3',
               'log_titer_median', 'titer_gsd', 'titer_half_life_days', 'hill_slope',
               'maternal_efficacy', 'p_symp_age_0_6', 'p_symp_age_6_11', 'p_symp_age_12plus']
BOUNDS = [(np.log(0.05), np.log(1.5)), (0.1, 1.0), (0.0, 1.0), (0.0, 1.0),
          (np.log(4.0), np.log(60.0)), (1.3, 3.5), (25.0, 70.0), (1.5, 8.0),
          (0.5, 0.99), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]


def params_from_vec(x):
    d = dict(zip(PARAM_NAMES, x))
    return ODEParams(
        base_beta=float(np.exp(d['log_base_beta'])), sus_after_1=d['sus_after_1'],
        sus_r2=d['sus_r2'], sus_r3=d['sus_r3'],
        maternal_titer_median=float(np.exp(d['log_titer_median'])), maternal_titer_gsd=d['titer_gsd'],
        maternal_titer_half_life_days=d['titer_half_life_days'], maternal_hill_slope=d['hill_slope'],
        maternal_immunity_efficacy=d['maternal_efficacy'],
        birth_rate_per_1000=BIRTH_RATE, death_rate_per_1000=DEATH_RATE,
    ), {'<6m': d['p_symp_age_0_6'], '6-11m': d['p_symp_age_6_11'], '12plus': d['p_symp_age_12plus']}


DET_SYMP = 0.80 * 0.85
MONTHLY_D, QUARTERLY_D, SHED_DAYS, EIA = 30.4375, 91.3125, 13.0, 0.85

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


def model_predict(x):
    """Same as exp64's model_predict, but ALSO returns the raw (age_m, p0)
    cohort-ODE solution for precise continuous interpolation in the
    corrected survival likelihood, instead of only the monthly-GRID-
    snapped S."""
    p, p_symp_age = params_from_vec(x)
    sol_age = simulate_age(p, n_agents=40_000, years=60, n_eval=400)
    Y = sol_age.y[:, -1].reshape(N_AGE_BINS, N_STATE)
    N_total = Y.sum()
    IS_total = Y[:, IDX_IS].sum(); IA_total = Y[:, IDX_IA].sum()
    foi_eq = N_CONTACTS * p.base_beta * (IS_total + 0.1 * IA_total) / N_total

    age_bin_labels = ['<6m', '6-11m', '12-23m', '24-35m']
    ir_symp = {}
    for a, label in enumerate(age_bin_labels):
        y = Y[a]; n_a = y.sum()
        s_weighted = float((p.sigma * y[IDX_S]).sum())
        incidence_per_day = foi_eq * s_weighted / n_a
        ps = p_symp_age['<6m'] if label == '<6m' else (p_symp_age['6-11m'] if label == '6-11m' else p_symp_age['12plus'])
        ir_symp[label] = incidence_per_day * (365.25 / 12.0) * 100 * ps * DET_SYMP

    cp = CohortParams(foi_eq=foi_eq, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration,
                       p_symp_age=p_symp_age)
    sol_c = simulate_cohort(cp, max_age_months=40, n_eval=600)
    age_m, p0, p1, p2 = detected_count_distribution(sol_c)

    d1_at_cens = np.interp(CENS_AGES, age_m, p1)
    d2_at_cens = np.interp(CENS_AGES, age_m, p2)
    sum_d1plus = float((d1_at_cens + d2_at_cens).sum())
    sum_d2plus = float(d2_at_cens.sum())
    repeat_frac = sum_d2plus / sum_d1plus if sum_d1plus > 0 else 0.0

    return dict(ir_symp=ir_symp, repeat_frac=repeat_frac, age_m=age_m, p0=p0, foi_eq=foi_eq)


EVAL_TIMEOUT_S = 20.0


class _EvalTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _EvalTimeout()


def composite_logL(x):
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, EVAL_TIMEOUT_S)
    try:
        pred = model_predict(x)
    except Exception:
        return -1e6
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)
    ll = 0.0
    for b in IR_BINS:
        label = {'<6 m': '<6m', '6-11 m': '6-11m', '12-23 m': '12-23m'}[b]
        cases, PT = IR_DATA[b]
        lam = pred['ir_symp'][label] / 100.0 * PT
        if lam <= 0:
            return -1e6
        ll += cases * np.log(lam) - lam
    p_rep = min(max(pred['repeat_frac'], 1e-6), 1 - 1e-6)
    ll += REPEAT_OBS * np.log(p_rep) + (REPEAT_N - REPEAT_OBS) * np.log(1 - p_rep)
    age_m, p0 = pred['age_m'], pred['p0']
    for a, ev in FIRSTINF:
        if ev == 1:
            lo, hi = bin_edges_for_age(a)
            s_lo = np.interp(lo, age_m, p0); s_hi = np.interp(hi, age_m, p0)
            ll += np.log(max(s_lo - s_hi, EPS))
        else:
            s_a = np.interp(a, age_m, p0)
            ll += np.log(max(s_a, EPS))
    return float(ll)


def neg_logL(x):
    return -composite_logL(x)


if __name__ == '__main__':
    seed = int(sys.argv[1])
    RUNS_FILE = OUT_DIR / 'seed_runs_age_binned.jsonl'
    POOL_FILE = OUT_DIR / 'pooled_candidates_age_binned.jsonl'
    TOP_K_PER_RUN = 8

    print(f"\n=== seed {seed} (visit-binned survival likelihood, age_binned) ===")
    t0 = time.time()
    result = differential_evolution(neg_logL, BOUNDS, maxiter=60, popsize=15, tol=1e-6,
                                     seed=seed, workers=-1, updating='deferred', polish=True)
    dt = time.time() - t0
    best_logL = -result.fun
    best_params = dict(zip(PARAM_NAMES, result.x))
    pred = model_predict(result.x)
    q25 = float(np.interp(0.75, pred['p0'][::-1], pred['age_m'][::-1])) if pred['p0'].min() <= 0.75 else float('nan')
    print(f"seed {seed}: best logL={best_logL:.2f}  nit={result.nit}  nfev={result.nfev}  [{dt:.0f}s]")
    print(f"  achieved: <6m={pred['ir_symp']['<6m']:.3f}  6-11m={pred['ir_symp']['6-11m']:.3f}  "
          f"12-23m={pred['ir_symp']['12-23m']:.3f}  repeat_frac={pred['repeat_frac']:.3f}  Q25={q25:.1f}mo")

    with RUNS_FILE.open('a') as f:
        f.write(json.dumps(dict(seed=seed, best_logL=best_logL, best_params=best_params,
                                 nit=int(result.nit), nfev=int(result.nfev), wall_s=dt,
                                 achieved=dict(ir_symp=pred['ir_symp'], repeat_frac=pred['repeat_frac'], q25=q25))) + '\n')

    energies = np.asarray(result.population_energies)
    order = np.argsort(energies)[:TOP_K_PER_RUN]
    with POOL_FILE.open('a') as f:
        for rank, i in enumerate(order):
            params = dict(zip(PARAM_NAMES, result.population[i]))
            f.write(json.dumps(dict(seed=seed, rank=rank, logL=float(-energies[i]),
                                     params=params)) + '\n')
    print(f"  appended to {RUNS_FILE.name} and {POOL_FILE.name}")
