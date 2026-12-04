"""Exp 165 copy of exp127/run_one_seed_uk.py with modes madhi3 (Hasso shape + Madhi 2010 direct VE on the trial's 3-dose 6/10/14 wk schedule) and madhi3_its (plus the exp127 ITS population anchor). Original exp127 docstring: copy of exp124/run_one_seed_uk.py (Hasso Malawi curve) with a population-level anchor: mode 'its' = shape + Gaussian on the <12 m symptomatic population VE
(2-dose Rotarix 6/10 wk, coverage 0.89, take 0.6, FOI x1, no booster; the exp126 convention) against the Ndeketa et al. 2026 interrupted-time-series reduction in <1 y RVGE, 37% (95% CI 25-47)."""
"""Exp 120 worker: UK (England & Wales 2008-2012 pre-vaccine surveillance) fit of the exp101/112 symptom structures in the ODE cohort pipeline.
COPY of exp101/run_one_seed.py with UK data, demography, schedule, VE anchor and a wider base_beta bound.
Original exp101 docstring: refit Malawi models under the maternal-track vaccine mechanism.
Usage: run_one_seed.py <model> <mode> <seed> [m]    model in {infage, mono, agebinned, infnum}; mode in {shape, ve}
  infage    : exp100 model (p_age x monotone order multipliers)
  mono      : exp99 model (single p_symp_order1 with monotone ratios r2, r3)
  agebinned : exp97 age_binned (3 p_age, no order effect)
  infnum    : exp96/97 unconstrained infnum (free, non-monotone P(symp) for orders 1, 2, 3+)
Vaccine: p_M = m * p_U, p_U solved so the AVERAGE 2-dose course seroconversion = 0.6 (see README.md).
`shape` = exp96 multinomial case-age-shape likelihood (vaccine-independent, so m-independent);
`ve` adds exp97's VE Gaussian (Madhi 49.4% +- 12.5%, 10wk-12mo). Env: WORKERS (default 50), SMOKE=1 (tiny DE), OUT_OVERRIDE."""
import sys, os, pathlib, time, signal, json
import numpy as np, pandas as pd
from scipy.optimize import differential_evolution

HERE = pathlib.Path(__file__).resolve().parent
CALIB = HERE.parents[1]
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(HERE.parents[0] / '54_india_ode_approximation'))
sys.path.insert(0, str(HERE.parents[0] / '55_india_age_structured_ode'))
sys.path.insert(0, str(HERE.parents[0] / '101_malawi_maternal_vaccine_interaction'))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / '106_history_dependent_booster')); sys.path.insert(0, str(HERE.parents[0] / '103_population_impact_booster_maternal_ridges'))
import pop_model_hist as PM
from ode_model import ODEParams
from ode_model_age import simulate_age, N_CONTACTS, IDX_IS, IDX_IA, N_STATE, N_AGE_BINS
from cohort_model_infnum_age_maternal import (CohortParams, simulate_cohort, cum_symp_curve, solve_p_U)

OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)
COUNTRY = os.environ['HASSO_COUNTRY']   # bangladesh | india | malawi
SIGMA_DIV = float(os.environ.get('SIGMA_DIV', '1')); BETA_HI = float(os.environ.get('BETA_HI', '3.0')); VARIANT = os.environ.get('VARIANT', 'wide')
BIRTH_RATE, DEATH_RATE = {'bangladesh': (19, 6), 'india': (16, 7), 'malawi': (35, 8)}[COUNTRY]
MAX_AGE_MONTHS = 60.0
DOSE_AGES_DAYS = [61.0, 91.0]   # England: Rotarix at 2 and 3 months (PMC6668223)
T_COURSE = 0.9    # HIC seroconversion (exp30 validated at 0.9)
VE_LO_M, VE_HI_M = 4.0, 12.0   # >= 4 m (past the last dose), < 12 m: the paper's <12 m stratum
VE_TARGET, VE_SIGMA = 0.85, 0.0434   # test-negative 2-dose VE <12 m: 85% (74-91), sigma = CI width / 3.92

_tgt = pd.read_csv(HERE / f'hasso_{COUNTRY}_case_age.csv')
BIN_LO = _tgt['age_lo_m'].values.astype(float); BIN_HI = _tgt['age_hi_m'].values.astype(float)
BIN_POS = _tgt['positives'].values.astype(float)

BASE_NAMES = ['log_base_beta', 'sus_after_1', 'sus_r2', 'sus_r3', 'log_titer_median', 'titer_gsd',
              'titer_half_life_days', 'hill_slope', 'maternal_efficacy']
BASE_BOUNDS = [(np.log(0.02), np.log(BETA_HI)), (0.1, 1.0), (0.0, 1.0), (0.0, 1.0), (np.log(4.0), np.log(60.0)),
               (1.3, 3.5), (25.0, 70.0), (1.5, 8.0), (0.5, 0.99)]
SYMP_NAMES = {'infage': ['p_symp_age_0_6', 'p_symp_age_6_11', 'p_symp_age_12plus', 'symp_r2', 'symp_r3'],
              'mono': ['p_symp_order1', 'p_symp_r2', 'p_symp_r3'],
              'agebinned': ['p_symp_age_0_6', 'p_symp_age_6_11', 'p_symp_age_12plus'],
              'infnum': ['p_symp_order1', 'p_symp_order2', 'p_symp_order3plus']}


def names_bounds(model):
    n = BASE_NAMES + SYMP_NAMES[model]
    return n, BASE_BOUNDS + [(0.0, 1.0)] * len(SYMP_NAMES[model])


def symp_from(d, model):
    """-> (p_symp_age dict, order_mult list)"""
    if model == 'infage':
        return ({'<6m': d['p_symp_age_0_6'], '6-11m': d['p_symp_age_6_11'], '12plus': d['p_symp_age_12plus']},
                [1.0, d['symp_r2'], d['symp_r2'] * d['symp_r3']])
    if model == 'infnum':   # p_age = 1, order multipliers are the per-order probabilities themselves
        return {'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, [d['p_symp_order1'], d['p_symp_order2'], d['p_symp_order3plus']]
    if model == 'mono':
        p1 = d['p_symp_order1']
        return {'<6m': p1, '6-11m': p1, '12plus': p1}, [1.0, d['p_symp_r2'], d['p_symp_r2'] * d['p_symp_r3']]
    return ({'<6m': d['p_symp_age_0_6'], '6-11m': d['p_symp_age_6_11'], '12plus': d['p_symp_age_12plus']}, [1.0, 1.0, 1.0])


def params_from_vec(x, model):
    names, _ = names_bounds(model)
    d = dict(zip(names, x))
    return ODEParams(
        base_beta=float(np.exp(d['log_base_beta'])), sus_after_1=d['sus_after_1'], sus_r2=d['sus_r2'], sus_r3=d['sus_r3'],
        maternal_titer_median=float(np.exp(d['log_titer_median'])), maternal_titer_gsd=d['titer_gsd'],
        maternal_titer_half_life_days=d['titer_half_life_days'], maternal_hill_slope=d['hill_slope'],
        maternal_immunity_efficacy=d['maternal_efficacy'], birth_rate_per_1000=BIRTH_RATE, death_rate_per_1000=DEATH_RATE,
    ), symp_from(d, model)


EVAL_TIMEOUT_S = 25.0


class _EvalTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _EvalTimeout()


ITS_TARGET, ITS_SIGMA = 0.37, (0.47 - 0.25) / 3.92 / SIGMA_DIV   # <1 y population impact, ITS (Ndeketa et al. 2026 preprint)
ITS_COV, ITS_TAKE, ITS_DOSES, M_FIX = 0.89, 0.6, [42.0, 70.0], 0.43
# Madhi et al. 2010 NEJM, Malawi arm, pooled vaccine groups: severe RVGE efficacy 49.4% (95% CI 19.2-68.3); trial doses at 6, 10, 14 weeks.
# Per-dose take is shared with the programme anchors: p_U solved so the 2-dose 42/70 d programme course has take 0.6 (T_PROG); the Madhi arm applies that per-dose take at 42/70/98 d.
MADHI_TARGET, MADHI_SIGMA = 0.494, (0.683 - 0.192) / 3.92 / SIGMA_DIV
MADHI_DOSES = [42.0, 70.0, 98.0]; MADHI_LO_M, MADHI_HI_M = 112 / 30.4375, 12.0   # from 2 weeks after the third dose (16 wk) to 12 months
T_PROG = 0.6


def its_pop_ve(p, p_age, order_mult):
    """<12 m symptomatic population VE, exp126 grid cell (cov 0.89, take 0.6, 6mo layout, FOI x1), same weighting as exp126/analyze.py."""
    lay = PM.Layout(ITS_DOSES, '6mo'); spec = dict(p_age=p_age, order_mult=order_mult)
    pU = PM.course_to_per_dose(ITS_TAKE, M_FIX, p.mat_mean_duration, ITS_DOSES)
    if pU is None: return float('nan')
    sol, vp = PM.simulate(lay, p, pU, M_FIX * pU, ITS_COV, pb=0.0, pMb=0.0, booster_coverage=0.0); v = PM.summarize(sol, vp, spec)
    sol0, vp0 = PM.simulate(lay, p, 0.0, 0.0, 0.0, pb=0.0, pMb=0.0, booster_coverage=0.0); r = PM.summarize(sol0, vp0, spec)
    ir, iru, pct = np.array(v['ir_symp']), np.array(r['ir_symp']), np.array(v['pct']); idx = [0, 1]; w = pct[idx] / pct[idx].sum()
    return 1 - float(w @ ir[idx]) / float(w @ iru[idx])


def composite_logL(x, mode, model, m):
    old = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, EVAL_TIMEOUT_S)
    try:
        p, (p_age, order_mult) = params_from_vec(x, model)
        Y = simulate_age(p, n_agents=40_000, years=60, n_eval=400).y[:, -1].reshape(N_AGE_BINS, N_STATE)
        foi_eq = N_CONTACTS * p.base_beta * (Y[:, IDX_IS].sum() + 0.1 * Y[:, IDX_IA].sum()) / Y.sum()
        cp = CohortParams(foi_eq=foi_eq, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration,
                          p_symp_age=p_age, order_mult=order_mult)
        age_u, cum_u = cum_symp_curve(simulate_cohort(cp, max_age_months=MAX_AGE_MONTHS, n_eval=1200))
        mass = np.clip(np.interp(BIN_HI, age_u, cum_u) - np.interp(BIN_LO, age_u, cum_u), 1e-12, None)
        nh_ll = float(np.sum(BIN_POS * np.log(mass / mass.sum())))
        ve = float('nan'); ve_ll = 0.0; p_U = float('nan')
        if mode in ('madhi3', 'madhi3_its'):
            p_U, feasible, _ = solve_p_U(T_PROG, m, p.mat_mean_duration, ITS_DOSES)
            if not feasible: return -1e6, -1e6, float('nan'), float('nan')
            age_v, cum_v = cum_symp_curve(simulate_cohort(cp, max_age_months=MAX_AGE_MONTHS, n_eval=1200, dose_ages_days=MADHI_DOSES, coverage=1.0, take=p_U, take_M=m * p_U))
            u = np.interp(MADHI_HI_M, age_u, cum_u) - np.interp(MADHI_LO_M, age_u, cum_u); v = np.interp(MADHI_HI_M, age_v, cum_v) - np.interp(MADHI_LO_M, age_v, cum_v)
            ve = 1 - v / u if u > 0 else float('nan'); ve_ll = -0.5 * ((ve - MADHI_TARGET) / MADHI_SIGMA) ** 2 if np.isfinite(ve) else -1e6
            if mode == 'madhi3_its':
                ve_i = its_pop_ve(p, p_age, order_mult); ve_ll += -0.5 * ((ve_i - ITS_TARGET) / ITS_SIGMA) ** 2 if np.isfinite(ve_i) else -1e6
        if mode == 'its':
            ve = its_pop_ve(p, p_age, order_mult)
            ve_ll = -0.5 * ((ve - ITS_TARGET) / ITS_SIGMA) ** 2 if np.isfinite(ve) else -1e6
        if mode == 've':
            p_U, feasible, _ = solve_p_U(T_COURSE, m, p.mat_mean_duration, DOSE_AGES_DAYS)
            if not feasible:
                return -1e6, -1e6, float('nan'), float('nan')   # course take 0.6 unreachable at this m / duration
            age_v, cum_v = cum_symp_curve(simulate_cohort(cp, max_age_months=MAX_AGE_MONTHS, n_eval=1200,
                                                          dose_ages_days=DOSE_AGES_DAYS, coverage=1.0,
                                                          take=p_U, take_M=m * p_U))
            u = np.interp(VE_HI_M, age_u, cum_u) - np.interp(VE_LO_M, age_u, cum_u)
            v = np.interp(VE_HI_M, age_v, cum_v) - np.interp(VE_LO_M, age_v, cum_v)
            ve = 1 - v / u if u > 0 else float('nan')
            ve_ll = -0.5 * ((ve - VE_TARGET) / VE_SIGMA) ** 2 if np.isfinite(ve) else -1e6
    except Exception:
        return -1e6, -1e6, float('nan'), float('nan')
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)
    return nh_ll + ve_ll, nh_ll, ve, p_U


class _Neg:
    """Picklable objective (DE's worker pool can't pickle a closure)."""
    def __init__(self, mode, model, m):
        self.mode, self.model, self.m = mode, model, m

    def __call__(self, x):
        return -composite_logL(x, self.mode, self.model, self.m)[0]


if __name__ == '__main__':
    model, mode, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    m = float(sys.argv[4]) if len(sys.argv) > 4 else 0.43
    assert model in SYMP_NAMES and mode in ('shape', 've')
    names, bounds = names_bounds(model)
    smoke = bool(os.environ.get('SMOKE'))
    workers = int(os.environ.get('WORKERS', 50))
    print(f"=== exp101 {model} {mode} seed {seed} m={m} workers={workers}{' SMOKE' if smoke else ''} ===", flush=True)
    t0 = time.time()
    res = differential_evolution(_Neg(mode, model, m), bounds, maxiter=1 if smoke else 60, popsize=2 if smoke else 15,
                                 tol=1e-6, seed=seed, workers=2 if smoke else workers, updating='deferred',
                                 polish=not smoke)
    joint, nh, ve, p_U = composite_logL(res.x, mode, model, m)
    bp = dict(zip(names, res.x))
    p, (p_age, order_mult) = params_from_vec(res.x, model)
    print(f"seed {seed}: joint={joint:.2f} nh={nh:.2f} ve={ve:.4f} p_U={p_U:.3f} mat={p.mat_mean_duration:.0f}d "
          f"p_age={p_age['<6m']:.2f}/{p_age['6-11m']:.2f}/{p_age['12plus']:.2f} mult={order_mult[1]:.2f}/{order_mult[2]:.2f} "
          f"[{time.time() - t0:.0f}s]", flush=True)
    tag = f"m{int(round(m * 100)):03d}"
    with (OUT_DIR / f'seed_runs_{model}_{mode}_{tag}.jsonl').open('a') as f:
        f.write(json.dumps(dict(model=model, mode=mode, seed=seed, m=m, joint_logL=joint, nh_logL=nh, ve=ve, p_U=p_U,
                                mat_mean_d=p.mat_mean_duration, best_params=bp, p_symp_age=p_age, order_mult=order_mult,
                                nit=int(res.nit), nfev=int(res.nfev), wall_s=time.time() - t0)) + '\n')
