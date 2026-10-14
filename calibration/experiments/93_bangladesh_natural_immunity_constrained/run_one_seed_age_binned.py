"""Exp 93, age_binned worker. Same as exp92 (corrected natural-history
likelihood + two vaccine-VE windows) PLUS a third Gaussian term: a
NATURAL-IMMUNITY constraint on sus_after_1, from PROVIDE's All-RVD
natural-immunity estimate (61.5%+-0.0714 protection after one prior
infection, same 18wk-2y window) -- independent of the vaccine/take
assumption entirely. See README.md.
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
from cohort_model_age_binned import CohortParams, simulate_cohort, detected_count_distribution, cum_symp_curve
import process_incidence_maled as P

OUT_DIR = HERE / 'outputs'
FIG_DIR = HERE / 'figures'
OUT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(exist_ok=True)

SITE = 'bangladesh'
BIRTH_RATE, DEATH_RATE = 19, 6
IR_BINS = ['<6 m', '6-11 m', '12-23 m']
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
QUARTER_WIDTH = 3.0

DOSE_AGES_DAYS = [42.0, 70.0, 98.0]  # assumed Rotavac-like schedule: 6, 10, 14 weeks
TAKE = 0.74                          # fixed, unchanged from exp67 -- not revisited here

# PROVIDE All-RVD traditional (unadjusted) per-protocol estimates, split by year
Y1_LO_M, Y1_HI_M = 18 * 7 / 30.4375, 12.0   # ~4.14 to 12mo
Y2_LO_M, Y2_HI_M = 12.0, 24.0
VE_TARGET_Y1, VE_SIGMA_Y1 = 0.507, 0.0788   # 95% CI 32.9-63.8%
VE_TARGET_Y2, VE_SIGMA_Y2 = 0.244, 0.1574   # 95% CI -12.5-49.2%

# Natural-immunity constraint: protection from ONE prior (any-severity)
# RVD episode, same 18wk-2y window, PROVIDE's All-RVD estimate (independent
# of vaccine/take entirely -- compares a cohort forced to order-1 via a
# single certain "infection-equivalent" shift against the naturally-naive
# cohort).
NI_LO_M, NI_HI_M = Y1_LO_M, 24.0
NI_TARGET, NI_SIGMA = 0.615, 0.0714         # 95% CI 45.0-73.0%

MAX_AGE_MONTHS = 26.0


def bin_edges_for_age(a):
    if a < SWITCH_AGE:
        lo = np.floor(a); hi = lo + 1.0
    else:
        k = np.floor((a - SWITCH_AGE) / QUARTER_WIDTH)
        lo = SWITCH_AGE + k * QUARTER_WIDTH
        hi = lo + QUARTER_WIDTH
    return lo, hi


def model_predict(x):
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

    return dict(ir_symp=ir_symp, repeat_frac=repeat_frac, age_m=age_m, p0=p0,
                foi_eq=foi_eq, sigma=p.sigma, mat_mean_duration=p.mat_mean_duration, p_symp_age=p_symp_age)


def rate_window(cp, dose, lo_m, hi_m):
    sol = simulate_cohort(cp, max_age_months=MAX_AGE_MONTHS, n_eval=600,
                           dose_ages_days=DOSE_AGES_DAYS if dose else None,
                           coverage=1.0 if dose else 0.0, take=TAKE if dose else 0.0)
    age_m, cum_symp = cum_symp_curve(sol)
    c_lo = np.interp(lo_m, age_m, cum_symp)
    c_hi = np.interp(hi_m, age_m, cum_symp)
    return c_hi - c_lo


def rate_window_natural_immunity(cp, prior_infected, lo_m, hi_m):
    """Compares a cohort certainly shifted to order-1 (one prior infection,
    by construction) at the window start, vs. the naturally-naive cohort --
    same mechanism as rate_window's dose logic, but a single certain
    "infection-equivalent" shift (coverage=1.0, take=1.0) at lo_m instead of
    the 3-dose Rotavac schedule."""
    if prior_infected:
        dose_day = lo_m * 30.4375
        sol = simulate_cohort(cp, max_age_months=MAX_AGE_MONTHS, n_eval=600,
                               dose_ages_days=[dose_day], coverage=1.0, take=1.0)
    else:
        sol = simulate_cohort(cp, max_age_months=MAX_AGE_MONTHS, n_eval=600)
    age_m, cum_symp = cum_symp_curve(sol)
    c_lo = np.interp(lo_m, age_m, cum_symp)
    c_hi = np.interp(hi_m, age_m, cum_symp)
    return c_hi - c_lo


EVAL_TIMEOUT_S = 30.0  # extra headroom: 2 extra cohort sims per eval (Y1, Y2) now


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
        return -1e6, -1e6, float('nan'), float('nan'), float('nan')
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)

    ll = 0.0
    for b in IR_BINS:
        label = {'<6 m': '<6m', '6-11 m': '6-11m', '12-23 m': '12-23m'}[b]
        cases, PT = IR_DATA[b]
        lam = pred['ir_symp'][label] / 100.0 * PT
        if lam <= 0:
            return -1e6, -1e6, float('nan'), float('nan'), float('nan')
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
    nh_ll = float(ll)

    cp = CohortParams(foi_eq=pred['foi_eq'], sigma=pred['sigma'],
                       mat_mean_duration_days=pred['mat_mean_duration'], p_symp_age=pred['p_symp_age'])
    unvax_y1 = rate_window(cp, dose=False, lo_m=Y1_LO_M, hi_m=Y1_HI_M)
    vax_y1 = rate_window(cp, dose=True, lo_m=Y1_LO_M, hi_m=Y1_HI_M)
    ve_y1 = 1.0 - vax_y1 / unvax_y1 if unvax_y1 > 0 else float('nan')
    unvax_y2 = rate_window(cp, dose=False, lo_m=Y2_LO_M, hi_m=Y2_HI_M)
    vax_y2 = rate_window(cp, dose=True, lo_m=Y2_LO_M, hi_m=Y2_HI_M)
    ve_y2 = 1.0 - vax_y2 / unvax_y2 if unvax_y2 > 0 else float('nan')

    naive_ni = rate_window_natural_immunity(cp, prior_infected=False, lo_m=NI_LO_M, hi_m=NI_HI_M)
    exposed_ni = rate_window_natural_immunity(cp, prior_infected=True, lo_m=NI_LO_M, hi_m=NI_HI_M)
    ve_ni = 1.0 - exposed_ni / naive_ni if naive_ni > 0 else float('nan')

    ve_ll = 0.0
    ve_ll += -0.5 * ((ve_y1 - VE_TARGET_Y1) / VE_SIGMA_Y1) ** 2 if np.isfinite(ve_y1) else -1e6
    ve_ll += -0.5 * ((ve_y2 - VE_TARGET_Y2) / VE_SIGMA_Y2) ** 2 if np.isfinite(ve_y2) else -1e6
    ve_ll += -0.5 * ((ve_ni - NI_TARGET) / NI_SIGMA) ** 2 if np.isfinite(ve_ni) else -1e6
    return nh_ll + ve_ll, nh_ll, ve_y1, ve_y2, ve_ni


def neg_logL(x):
    r = composite_logL(x)
    return -r[0]


if __name__ == '__main__':
    seed = int(sys.argv[1])
    RUNS_FILE = OUT_DIR / 'seed_runs_age_binned.jsonl'

    print(f"\n=== seed {seed} (Y1={VE_TARGET_Y1}+-{VE_SIGMA_Y1}, Y2={VE_TARGET_Y2}+-{VE_SIGMA_Y2}, "
          f"NI={NI_TARGET}+-{NI_SIGMA}, take={TAKE}, age_binned) ===")
    t0 = time.time()
    result = differential_evolution(neg_logL, BOUNDS, maxiter=60, popsize=15, tol=1e-6,
                                     seed=seed, workers=-1, updating='deferred', polish=True)
    dt = time.time() - t0
    joint_ll, nh_ll, ve_y1, ve_y2, ve_ni = composite_logL(result.x)
    best_params = dict(zip(PARAM_NAMES, result.x))
    print(f"seed {seed}: joint_logL={joint_ll:.2f}  nh_logL={nh_ll:.2f}  ve_y1={ve_y1:.4f}  "
          f"ve_y2={ve_y2:.4f}  ve_ni={ve_ni:.4f}  [{dt:.0f}s]")

    with RUNS_FILE.open('a') as f:
        f.write(json.dumps(dict(seed=seed, joint_logL=joint_ll, nh_logL=nh_ll, ve_y1=ve_y1, ve_y2=ve_y2,
                                 ve_ni=ve_ni, best_params=best_params, nit=int(result.nit),
                                 nfev=int(result.nfev), wall_s=dt)) + '\n')
    print(f"  appended to {RUNS_FILE.name}")
