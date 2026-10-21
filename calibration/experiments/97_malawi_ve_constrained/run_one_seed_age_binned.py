"""Exp 97, age_binned worker. Joint natural-history (exp96 Step A's
multinomial shape likelihood) + VE-constrained (Madhi et al. 2010 NEJM
Malawi infant efficacy, cross-validated by the Pitzer-group real-world
estimate) refit. TAKE=0.6 fixed (borrowed from Bangladesh's own
seroconversion-justified value, no independent Malawi estimate yet).
See README.md.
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

BIRTH_RATE, DEATH_RATE = 35, 8
MAX_AGE_MONTHS = 60.0
DOSE_AGES_DAYS = [42.0, 70.0]          # Rotarix, 6 and 10 weeks
TAKE = 0.6                              # fixed, borrowed from Bangladesh's seroconversion evidence
VE_LO_M, VE_HI_M = 70 / 30.4375, 12.0   # 10wk-12mo, matches exp96 Step B
VE_TARGET, VE_SIGMA = 0.494, 0.125      # Madhi et al. 2010 NEJM, Malawi arm (95% CI 19.2-68.3)

_tgt = pd.read_csv(CALIB / 'maled_data' / 'malawi_prevax_case_age_dist.csv')
BIN_LO = _tgt['age_lo_m'].values.astype(float)
BIN_HI = _tgt['age_hi_m'].values.astype(float)
BIN_POS = _tgt['positives'].values.astype(float)
print(f"[malawi, age_binned, VE-constrained] Targets: {len(BIN_LO)} shape bins, "
      f"VE target={VE_TARGET}+-{VE_SIGMA}, take={TAKE}")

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


EVAL_TIMEOUT_S = 25.0


class _EvalTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _EvalTimeout()


def composite_logL(x):
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, EVAL_TIMEOUT_S)
    try:
        p, p_symp = params_from_vec(x)
        sol_age = simulate_age(p, n_agents=40_000, years=60, n_eval=400)
        Y = sol_age.y[:, -1].reshape(N_AGE_BINS, N_STATE)
        N_total = Y.sum(); IS_total = Y[:, IDX_IS].sum(); IA_total = Y[:, IDX_IA].sum()
        foi_eq = N_CONTACTS * p.base_beta * (IS_total + 0.1 * IA_total) / N_total

        cp = CohortParams(foi_eq=foi_eq, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration,
                           p_symp_age=p_symp)
        sol_u = simulate_cohort(cp, max_age_months=MAX_AGE_MONTHS, n_eval=1200)
        age_m_u, cum_u = cum_symp_curve(sol_u)

        c_lo = np.interp(BIN_LO, age_m_u, cum_u)
        c_hi = np.interp(BIN_HI, age_m_u, cum_u)
        bin_mass = np.clip(c_hi - c_lo, 1e-12, None)
        p_model = bin_mass / bin_mass.sum()
        nh_ll = float(np.sum(BIN_POS * np.log(p_model)))

        sol_v = simulate_cohort(cp, max_age_months=MAX_AGE_MONTHS, n_eval=1200,
                                 dose_ages_days=DOSE_AGES_DAYS, coverage=1.0, take=TAKE)
        age_m_v, cum_v = cum_symp_curve(sol_v)
        unvax_window = np.interp(VE_HI_M, age_m_u, cum_u) - np.interp(VE_LO_M, age_m_u, cum_u)
        vax_window = np.interp(VE_HI_M, age_m_v, cum_v) - np.interp(VE_LO_M, age_m_v, cum_v)
        ve = 1 - vax_window / unvax_window if unvax_window > 0 else float('nan')
        ve_ll = -0.5 * ((ve - VE_TARGET) / VE_SIGMA) ** 2 if np.isfinite(ve) else -1e6
    except Exception:
        return -1e6, -1e6, float('nan')
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)
    return nh_ll + ve_ll, nh_ll, ve


def neg_logL(x):
    return -composite_logL(x)[0]


if __name__ == '__main__':
    seed = int(sys.argv[1])
    RUNS_FILE = OUT_DIR / 'seed_runs_age_binned.jsonl'

    print(f"\n=== seed {seed} (Malawi VE-constrained, age_binned) ===")
    t0 = time.time()
    result = differential_evolution(neg_logL, BOUNDS, maxiter=60, popsize=15, tol=1e-6,
                                     seed=seed, workers=-1, updating='deferred', polish=True)
    dt = time.time() - t0
    joint_ll, nh_ll, ve = composite_logL(result.x)
    best_params = dict(zip(PARAM_NAMES, result.x))
    print(f"seed {seed}: joint_logL={joint_ll:.2f}  nh_logL={nh_ll:.2f}  ve={ve:.4f}  [{dt:.0f}s]")

    with RUNS_FILE.open('a') as f:
        f.write(json.dumps(dict(seed=seed, joint_logL=joint_ll, nh_logL=nh_ll, ve=ve,
                                 best_params=best_params, nit=int(result.nit), nfev=int(result.nfev),
                                 wall_s=dt)) + '\n')
    print(f"  appended to {RUNS_FILE.name}")
