"""Exp 100 worker: infnum with age-binned P(symptomatic) times a monotone
order multiplier (m1=1, m2=r2, m3+=r2*r3, r in [0,1]); see README.md.
Usage: run_one_seed.py <shape|ve> <seed>. `shape` = exp96's multinomial
case-age-shape likelihood; `ve` adds exp97's VE Gaussian term. See README.md.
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
from cohort_model_infnum_age import CohortParams, simulate_cohort, cum_symp_curve

OUT_DIR = HERE / 'outputs'
OUT_DIR.mkdir(exist_ok=True)

BIRTH_RATE, DEATH_RATE = 35, 8
MAX_AGE_MONTHS = 60.0
DOSE_AGES_DAYS = [42.0, 70.0]
TAKE = 0.6
VE_LO_M, VE_HI_M = 70 / 30.4375, 12.0
VE_TARGET, VE_SIGMA = 0.494, 0.125

_tgt = pd.read_csv(CALIB / 'maled_data' / 'malawi_prevax_case_age_dist.csv')
BIN_LO = _tgt['age_lo_m'].values.astype(float)
BIN_HI = _tgt['age_hi_m'].values.astype(float)
BIN_POS = _tgt['positives'].values.astype(float)

PARAM_NAMES = ['log_base_beta', 'sus_after_1', 'sus_r2', 'sus_r3',
               'log_titer_median', 'titer_gsd', 'titer_half_life_days', 'hill_slope',
               'maternal_efficacy', 'p_symp_age_0_6', 'p_symp_age_6_11', 'p_symp_age_12plus',
               'symp_r2', 'symp_r3']
BOUNDS = [(np.log(0.05), np.log(1.5)), (0.1, 1.0), (0.0, 1.0), (0.0, 1.0),
          (np.log(4.0), np.log(60.0)), (1.3, 3.5), (25.0, 70.0), (1.5, 8.0),
          (0.5, 0.99), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]


def symp_from(d):
    p_age = {'<6m': d['p_symp_age_0_6'], '6-11m': d['p_symp_age_6_11'], '12plus': d['p_symp_age_12plus']}
    return p_age, [1.0, d['symp_r2'], d['symp_r2'] * d['symp_r3']]


def params_from_vec(x):
    d = dict(zip(PARAM_NAMES, x))
    return ODEParams(
        base_beta=float(np.exp(d['log_base_beta'])), sus_after_1=d['sus_after_1'],
        sus_r2=d['sus_r2'], sus_r3=d['sus_r3'],
        maternal_titer_median=float(np.exp(d['log_titer_median'])), maternal_titer_gsd=d['titer_gsd'],
        maternal_titer_half_life_days=d['titer_half_life_days'], maternal_hill_slope=d['hill_slope'],
        maternal_immunity_efficacy=d['maternal_efficacy'],
        birth_rate_per_1000=BIRTH_RATE, death_rate_per_1000=DEATH_RATE,
    ), symp_from(d)


EVAL_TIMEOUT_S = 25.0


class _EvalTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _EvalTimeout()


def composite_logL(x, mode):
    old = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, EVAL_TIMEOUT_S)
    try:
        p, (p_age, order_mult) = params_from_vec(x)
        Y = simulate_age(p, n_agents=40_000, years=60, n_eval=400).y[:, -1].reshape(N_AGE_BINS, N_STATE)
        foi_eq = N_CONTACTS * p.base_beta * (Y[:, IDX_IS].sum() + 0.1 * Y[:, IDX_IA].sum()) / Y.sum()
        cp = CohortParams(foi_eq=foi_eq, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration,
                           p_symp_age=p_age, order_mult=order_mult)
        age_u, cum_u = cum_symp_curve(simulate_cohort(cp, max_age_months=MAX_AGE_MONTHS, n_eval=1200))
        mass = np.clip(np.interp(BIN_HI, age_u, cum_u) - np.interp(BIN_LO, age_u, cum_u), 1e-12, None)
        nh_ll = float(np.sum(BIN_POS * np.log(mass / mass.sum())))
        ve = float('nan'); ve_ll = 0.0
        if mode == 've':
            age_v, cum_v = cum_symp_curve(simulate_cohort(cp, max_age_months=MAX_AGE_MONTHS, n_eval=1200,
                                                          dose_ages_days=DOSE_AGES_DAYS, coverage=1.0, take=TAKE))
            u = np.interp(VE_HI_M, age_u, cum_u) - np.interp(VE_LO_M, age_u, cum_u)
            v = np.interp(VE_HI_M, age_v, cum_v) - np.interp(VE_LO_M, age_v, cum_v)
            ve = 1 - v / u if u > 0 else float('nan')
            ve_ll = -0.5 * ((ve - VE_TARGET) / VE_SIGMA) ** 2 if np.isfinite(ve) else -1e6
    except Exception:
        return -1e6, -1e6, float('nan')
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)
    return nh_ll + ve_ll, nh_ll, ve


class _Neg:
    """Picklable objective (DE's worker pool can't pickle a closure over `mode`)."""
    def __init__(self, mode):
        self.mode = mode

    def __call__(self, x):
        return -composite_logL(x, self.mode)[0]


if __name__ == '__main__':
    mode, seed = sys.argv[1], int(sys.argv[2])
    assert mode in ('shape', 've')
    print(f"=== exp100 {mode}, seed {seed} (infnum, age x monotone-order P(symp)) ===", flush=True)
    t0 = time.time()
    res = differential_evolution(_Neg(mode), BOUNDS, maxiter=60, popsize=15, tol=1e-6,
                                 seed=seed, workers=-1, updating='deferred', polish=True)
    joint, nh, ve = composite_logL(res.x, mode)
    bp = dict(zip(PARAM_NAMES, res.x))
    p_age, order_mult = symp_from(bp)
    print(f"seed {seed}: joint={joint:.2f} nh={nh:.2f} ve={ve:.4f} p_age={p_age['<6m']:.3f}/{p_age['6-11m']:.3f}/{p_age['12plus']:.3f} "
          f"mult={order_mult[1]:.3f}/{order_mult[2]:.3f} "
          f"[{time.time() - t0:.0f}s]", flush=True)
    with (OUT_DIR / f'seed_runs_{mode}.jsonl').open('a') as f:
        f.write(json.dumps(dict(seed=seed, mode=mode, joint_logL=joint, nh_logL=nh, ve=ve, best_params=bp,
                                p_symp_age=p_age, order_mult=order_mult, nit=int(res.nit), nfev=int(res.nfev),
                                wall_s=time.time() - t0)) + '\n')
