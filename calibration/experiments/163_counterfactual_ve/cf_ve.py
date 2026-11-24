"""Exp 163 core: two-arm counterfactual cohort (vaccinated-everyone vs unvaccinated, same FOI) and the VE measures in README.md.
Uses exp101's maternal-aware cohort ODE (the model behind the exp102/132/141 direct-VE anchors)."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
for d in ('54_india_ode_approximation', '55_india_age_structured_ode', '101_malawi_maternal_vaccine_interaction', '102_india_bangladesh_maternal_vaccine_interaction'):
    sys.path.insert(0, str(EXPS / d))
sys.path.insert(0, str(EXPS.parent))
from ode_model import ODEParams
from ode_model_age import simulate_age, N_CONTACTS, IDX_IS, IDX_IA, N_STATE, N_AGE_BINS
import cohort_model_infnum_age_maternal as C
import maternal_common as MC   # exp102's solve_p_U: course take over ALL dose events (the exp102 India 3-dose cohort fits used this); exp101's C.solve_p_U uses only the first two doses

M_FIX = 0.43
RATES = dict(india=(16, 7), bangladesh=(19, 6), malawi=(35, 8))        # birth, death per 1000 (as exp140 SITES)
GLAD_SEV = (0.17, 0.23, 0.24, 0.24)                                     # EXTERNAL sensitivity only (Gladstone 2011 P(severe|symptomatic) by order; order 3+ = 0.24)
MD = 30.4375
HORIZON = 120.0   # months simulated (anchors use 60; extended to see convergence of the arms)


def make_params(bp, birth, death):
    return ODEParams(base_beta=float(np.exp(bp['log_base_beta'])), sus_after_1=bp['sus_after_1'], sus_r2=bp['sus_r2'], sus_r3=bp['sus_r3'],
                     maternal_titer_median=float(np.exp(bp['log_titer_median'])), maternal_titer_gsd=bp['titer_gsd'],
                     maternal_titer_half_life_days=bp['titer_half_life_days'], maternal_hill_slope=bp['hill_slope'],
                     maternal_immunity_efficacy=bp['maternal_efficacy'], birth_rate_per_1000=birth, death_rate_per_1000=death)


def foi_eq(p):
    Y = simulate_age(p, n_agents=40_000, years=60, n_eval=400).y[:, -1].reshape(N_AGE_BINS, N_STATE)
    return N_CONTACTS * p.base_beta * (Y[:, IDX_IS].sum() + 0.1 * Y[:, IDX_IA].sum()) / Y.sum()


def _s_blocks(Y, j):
    return sum(Y[C._block(j, 0, d)] for d in range(C.N_DET))


NB = C.N_COHORT_STATE            # base ODE states; augmented accumulators follow
I_ALL, I_SYM, I_SEV, I_S = NB, NB + 1, NB + 2, NB + 3


def rhs_aug(t, y, cp):
    """exp101's rhs plus exact accumulators (integrated by the solver, not by trapezoid): all new infections, true symptomatic, severe (external Gladstone sensitivity), and integrated susceptible mass"""
    dy = np.zeros(NB + 4); dy[:NB] = C.rhs_cohort(t, y[:NB], cp); age_m = t / MD
    a_all = a_sym = a_sev = s_tot = 0.0
    for j in range(C.N_ORDERS):
        S = sum(y[C._block(j, 0, d)] for d in range(C.N_DET)); ni = cp.foi * cp.sigma[j] * S
        ps = C.p_symp_of_order_age(j, age_m, cp.p_symp_age, cp.order_mult)
        a_all += ni; a_sym += ni * ps; a_sev += ni * ps * GLAD_SEV[j]; s_tot += S
    dy[I_ALL], dy[I_SYM], dy[I_SEV], dy[I_S] = a_all, a_sym, a_sev, s_tot
    return dy


def simulate_aug(cp, max_age_months, n_eval, dose_ages_days=None, coverage=0.0, take=0.0, take_M=None, take_list=None, take_M_list=None):
    """same segmentation as exp101 simulate_cohort (doses applied to the base states at dose ages), with the accumulators carried through"""
    from scipy.integrate import solve_ivp
    t_final = max_age_months * MD; y = np.zeros(NB + 4); y[0] = 1.0
    bounds = sorted(dose_ages_days or []) + [t_final]; t_prev = 0.0; T, Y = [], []
    for i, tb in enumerate(bounds):
        n_this = max(int(n_eval * (tb - t_prev) / t_final), 5); te = np.linspace(t_prev, tb, n_this)
        sol = solve_ivp(rhs_aug, (t_prev, tb), y, args=(cp,), method='BDF', t_eval=te, rtol=1e-9, atol=1e-10, max_step=1.0)
        st = 1 if T else 0; T.append(sol.t[st:]); Y.append(sol.y[:, st:]); y = sol.y[:, -1].copy()
        if i < len(bounds) - 1: y[:NB] = C._apply_vaccine_dose(y[:NB], coverage, take if take_list is None else take_list[i], take_M if take_M_list is None else take_M_list[i])   # per-dose take (take_list, in dose-day order) lets a booster take differently from the primary series
        t_prev = tb
    return np.concatenate(T), np.concatenate(Y, axis=1)


def solve_arms(bp, spec, site, T, doses, n_eval=7300, take_override=None, p_u_fn=None, extra_doses=None):
    """-> dict(feasible, pU, grid(days), per-arm cumulative arrays) or dict(feasible=False)"""
    p = make_params(bp, *RATES[site]); foi = foi_eq(p)
    cp = C.CohortParams(foi_eq=foi, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, p_symp_age=spec['p_age'], order_mult=list(spec['order_mult']))
    pU, feas, Tmax = (p_u_fn or C.solve_p_U)(T, M_FIX, p.mat_mean_duration, doses)
    if take_override is not None: pU, feas = take_override, True
    if not feas: return dict(feasible=False, Tmax=Tmax, mat=float(p.mat_mean_duration))
    grid = np.linspace(0, HORIZON * MD, int(HORIZON * 30) + 1)
    out = dict(feasible=True, pU=float(pU), foi=float(foi), mat=float(p.mat_mean_duration), grid=grid, cp=cp)
    ex = sorted(extra_doses or [])   # [(day, per-dose take)] appended after the primary doses, vaccinated arm only
    vkw = dict(dose_ages_days=list(doses) + [d for d, _ in ex], coverage=1.0, take=pU, take_M=M_FIX * pU)
    if ex: vkw.update(take_list=[pU] * len(doses) + [t for _, t in ex], take_M_list=[M_FIX * pU] * len(doses) + [M_FIX * t for _, t in ex])
    for arm, kw in (('u', {}), ('v', vkw)):
        t, Y = simulate_aug(cp, HORIZON, n_eval, **kw); ip = lambda y: np.interp(grid, t, y)
        Smass = sum(_s_blocks(Y, j) for j in range(C.N_ORDERS)); mat = Y[C.IDX_MAT].sum(0) + Y[C.N_COHORT_STATE_NOMV:NB].sum(0)
        out[arm] = dict(odecum=ip(Y[C.IDX_CUM_SYMP]), det=ip(Y[C.IDX_CUM_SYMP]), sym=ip(Y[I_SYM]), all=ip(Y[I_ALL]), sev=ip(Y[I_SEV]), S=ip(Y[I_S]), Sm=ip(Smass),
                        ever=ip(1.0 - Y[C.IDX_MAT].sum(0) - _s_blocks(Y, 0)), mass=Y[:C.N_COHORT_STATE_BASE].sum(0) + Y[C.N_COHORT_STATE_NOMV:NB].sum(0), sym_x_det=ip(Y[I_SYM]) * C.DET_SYMP)
    return out


def month_idx(grid, m): return int(round(m * MD)) if m * MD <= grid[-1] else len(grid) - 1


def interp_at(grid, y, m): return float(np.interp(m * MD, grid, y))


WINDOWS = [(0, 6), (6, 12), (12, 18), (18, 24), (24, 36), (36, 60), (60, 120)]
CUMT = (6, 12, 24, 36, 60, 120)


def _ratio_ve(cv, cu): return float('nan') if cu <= 0 else 1.0 - cv / cu


def measures(res, windows=WINDOWS, extra_windows=()):
    g = res['grid']; u, v = res['u'], res['v']; o = dict(windows={}, cum={}, avert={})
    for (a, b) in list(windows) + list(extra_windows):
        w = {}
        for out in ('det', 'sym', 'all', 'sev'):
            cu = interp_at(g, u[out], b) - interp_at(g, u[out], a); cv = interp_at(g, v[out], b) - interp_at(g, v[out], a)
            w[f've_{out}'] = _ratio_ve(cv, cu)
            if out == 'det': w['inc_u_per100births'] = 100 * cu
            # b1: rate per susceptible person-time (denominator = integral of S mass over the window, per arm)
            Du = interp_at(g, u['S'], b) - interp_at(g, u['S'], a); Dv = interp_at(g, v['S'], b) - interp_at(g, v['S'], a)
            w[f've_{out}_b1'] = float('nan') if Du <= 0 or Dv <= 0 or cu <= 0 else 1.0 - (cv / Dv) / (cu / Du)
            # b2: risk among children susceptible (S mass) at window start, per arm; NaN if no susceptible mass at the start (birth)
            Su0 = interp_at(g, u['Sm'], a); Sv0 = interp_at(g, v['Sm'], a)
            w[f've_{out}_b2'] = float('nan') if Su0 <= 1e-6 or Sv0 <= 1e-6 or cu <= 0 else 1.0 - (cv / Sv0) / (cu / Su0)
        w['ever_inf_u_at_end'] = interp_at(g, u['ever'], b)
        o['windows'][f'{a}-{b}'] = w
    for t in CUMT:
        o['cum'][t] = {out: _ratio_ve(interp_at(g, v[out], t), interp_at(g, u[out], t)) for out in ('det', 'sym', 'all', 'sev')}
    for out in ('det', 'sym', 'all', 'sev'):
        net = u[out] - v[out]; ipk = int(np.argmax(net)); pk = float(net[ipk]); fin = float(net[-1])
        o['avert'][out] = dict(net_per100={t: 100 * interp_at(g, net, t) for t in CUMT}, peak_per100=100 * pk, peak_age_m=float(g[ipk] / MD), final_per100=100 * fin,
                               retained=float(fin / pk) if pk > 0 else float('nan'), cu60_per100=100 * float(u[out][-1]))
    return o
