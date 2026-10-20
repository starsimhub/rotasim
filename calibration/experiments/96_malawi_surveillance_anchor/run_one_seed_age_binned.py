"""Exp 96, age_binned worker. Malawi natural-history SHAPE fit: multinomial
likelihood on the age-distribution of rotavirus-POSITIVE surveillance cases
(pre-vaccine, 1997-2011), not an absolute Poisson rate (no birth-cohort
denominator exists for Malawi -- surveillance-only, like UK's exp28).
Uses the cum_symp_curve() cohort-ODE machinery (same as exp92's VE-window
calculation) to get a continuous-age symptomatic-detected case DENSITY,
integrated over each of the data's 26 bins (monthly 0-23mo, then 24-36mo,
36-60mo). See README.md.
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
from ode_model import ODEParams
from ode_model_age import simulate_age, N_CONTACTS, IDX_IS, IDX_IA, N_STATE, N_AGE_BINS
from cohort_model_age_binned import CohortParams, simulate_cohort, cum_symp_curve

OUT_DIR = HERE / 'outputs'
FIG_DIR = HERE / 'figures'
OUT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(exist_ok=True)

BIRTH_RATE, DEATH_RATE = 35, 8   # Malawi, World Bank mid-range estimate across 1997-2024
MAX_AGE_MONTHS = 60.0

_tgt = pd.read_csv(CALIB / 'maled_data' / 'malawi_prevax_case_age_dist.csv')
BIN_LO = _tgt['age_lo_m'].values.astype(float)
BIN_HI = _tgt['age_hi_m'].values.astype(float)
BIN_POS = _tgt['positives'].values.astype(float)
TOTAL_POS = int(BIN_POS.sum())
print(f"[malawi, age_binned] Targets: {len(BIN_LO)} bins, total positives={TOTAL_POS}")

PARAM_NAMES = ['log_base_beta', 'sus_after_1', 'sus_r2', 'sus_r3',
               'log_titer_median', 'titer_gsd', 'titer_half_life_days', 'hill_slope',
               'maternal_efficacy', 'p_symp_age_0_6', 'p_symp_age_6_11', 'p_symp_age_12plus']
BOUNDS = [(np.log(0.05), np.log(1.5)), (0.1, 1.0), (0.0, 1.0), (0.0, 1.0),
          (np.log(4.0), np.log(60.0)), (1.3, 3.5), (25.0, 70.0), (1.5, 8.0),
          (0.5, 0.99), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]


def params_from_vec(x):
    d = dict(zip(PARAM_NAMES, x))
    p_symp = {'<6m': d['p_symp_age_0_6'], '6-11m': d['p_symp_age_6_11'], '12plus': d['p_symp_age_12plus']}
    return ODEParams(
        base_beta=float(np.exp(d['log_base_beta'])), sus_after_1=d['sus_after_1'],
        sus_r2=d['sus_r2'], sus_r3=d['sus_r3'],
        maternal_titer_median=float(np.exp(d['log_titer_median'])), maternal_titer_gsd=d['titer_gsd'],
        maternal_titer_half_life_days=d['titer_half_life_days'], maternal_hill_slope=d['hill_slope'],
        maternal_immunity_efficacy=d['maternal_efficacy'],
        birth_rate_per_1000=BIRTH_RATE, death_rate_per_1000=DEATH_RATE,
    ), p_symp


EVAL_TIMEOUT_S = 20.0


class _EvalTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _EvalTimeout()


def model_predict(x):
    p, p_symp = params_from_vec(x)
    sol_age = simulate_age(p, n_agents=40_000, years=60, n_eval=400)
    Y = sol_age.y[:, -1].reshape(N_AGE_BINS, N_STATE)
    N_total = Y.sum()
    IS_total = Y[:, IDX_IS].sum(); IA_total = Y[:, IDX_IA].sum()
    foi_eq = N_CONTACTS * p.base_beta * (IS_total + 0.1 * IA_total) / N_total

    cp = CohortParams(foi_eq=foi_eq, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration,
                       p_symp_age=p_symp)
    sol_c = simulate_cohort(cp, max_age_months=MAX_AGE_MONTHS, n_eval=1200)
    age_m, cum_symp = cum_symp_curve(sol_c)

    c_lo = np.interp(BIN_LO, age_m, cum_symp)
    c_hi = np.interp(BIN_HI, age_m, cum_symp)
    bin_mass = np.clip(c_hi - c_lo, 1e-12, None)
    return bin_mass / bin_mass.sum()


def composite_logL(x):
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, EVAL_TIMEOUT_S)
    try:
        p_model = model_predict(x)
    except Exception:
        return -1e6
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)
    # Multinomial log-likelihood on the shape of positive-case counts across bins
    # (UK exp28's method -- no absolute-rate target available for surveillance-only data)
    return float(np.sum(BIN_POS * np.log(p_model)))


def neg_logL(x):
    return -composite_logL(x)


if __name__ == '__main__':
    seed = int(sys.argv[1])
    RUNS_FILE = OUT_DIR / 'seed_runs_age_binned.jsonl'

    print(f"\n=== seed {seed} (Malawi multinomial shape fit, age_binned) ===")
    t0 = time.time()
    result = differential_evolution(neg_logL, BOUNDS, maxiter=60, popsize=15, tol=1e-6,
                                     seed=seed, workers=-1, updating='deferred', polish=True)
    dt = time.time() - t0
    best_logL = -result.fun
    best_params = dict(zip(PARAM_NAMES, result.x))
    p_model = model_predict(result.x)
    print(f"seed {seed}: best logL={best_logL:.2f}  nit={result.nit}  nfev={result.nfev}  [{dt:.0f}s]")

    with RUNS_FILE.open('a') as f:
        f.write(json.dumps(dict(seed=seed, best_logL=best_logL, best_params=best_params,
                                 nit=int(result.nit), nfev=int(result.nfev), wall_s=dt,
                                 p_model=p_model.tolist())) + '\n')
    print(f"  appended to {RUNS_FILE.name}")
