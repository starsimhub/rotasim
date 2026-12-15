"""Exp 178 (exp178 likelihood plus a Gaussian anchor on the cohort-ODE direct VE, Salinas 2005, see README.md; exp178 text follows): Mexico City birth cohort (datM.Rdata supplied by AK, based on the Lewnard et al. 2019 reanalysis of the Velazquez 1996 cohort; 200 children, 314 infections in the file vs 316 in Velazquez; provenance of the file and of its 60-day minimum repeat gap not verified; weekly stool + serology in the original study) fitted with the infnum / age_binned natural-history parameters on the GAP-TIME data.
Likelihood (analytic, no cohort ODE): per child, sequential intervals (num = number of prior infections).
 - First interval: time to first infection = Erlang(6, mean maternal duration) + Exp(foi); event density or censoring survival from birth (the exp102 cohort-model maternal stages).
 - Repeat intervals (num >= 1): the cohort model's refractory chain IS (mean 5 d) -> IA (8 d) -> R (91 d) -> S with infection at foi * sigma[min(num,3)]; left-truncated at 60 d because the data have no repeat gaps shorter than about 60 d (5th percentile 60 d): events and censorings with dt < 60 d are dropped, others contribute f(dt)/S(60) or S(dt)/S(60).
 - Diarrhea at each infection ~ Bernoulli: infnum p = order multiplier [min(num, 2)]; age_binned p = age weight of the age at infection (<6, 6-11, >=12 m). Infection detection is taken as complete (weekly stool + serology).
FOI = equilibrium FOI of the age-structured model at base_beta (exp102 machinery) with Mexico birth/death rates 26.8 / 5.81 per 1,000 (World Bank: 1990 29.4 / 6.15, 2000 24.2 / 5.48, midpoint; supplied by AK; env MX_BIRTH, MX_DEATH override). Priors as exp146-148/152 (sigma 0.61/0.48/0.33 sd 0.15; infnum P(symptomatic) 0.30/0.28/0.19 sd 0.10; maternal 180 d sd 50 d), switchable off.
Usage: run_one_fit.py <infnum|agebinned> <prior|noprior> <seed>. Env: WORKERS, SMOKE=1, OUT_OVERRIDE."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
if __name__ == '__main__': os.environ['MX_MODEL'], os.environ['MX_PRIOR'] = sys.argv[1], sys.argv[2]   # spawned pool workers re-import without argv
MODEL, PRIOR = os.environ['MX_MODEL'], os.environ['MX_PRIOR'] == 'prior'; assert MODEL in ('infnum', 'agebinned') and os.environ['MX_PRIOR'] in ('prior', 'noprior')
import numpy as np, pandas as pd
from scipy.linalg import expm
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; E102 = EXPS / '102_india_bangladesh_maternal_vaccine_interaction'
sys.path.insert(0, str(E102))
_s = importlib.util.spec_from_file_location('mx_worker', E102 / ('run_one_seed_bd_infnum_freetake.py' if MODEL == 'infnum' else 'run_one_seed_bd_age_binned_freetake.py')); B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)
BIRTH, DEATH = float(os.environ.get('MX_BIRTH', 26.8)), float(os.environ.get('MX_DEATH', 5.81))   # per 1,000: AK 2026-11-13 from World Bank, midpoint of the 1990 (29.4, 6.15) and 2000 (24.2, 5.48) Mexico values
B.BIRTH_RATE, B.DEATH_RATE = BIRTH, DEATH; B.BOUNDS[0] = (np.log(0.005), np.log(6.0))
# exp178: widen the bounds that exp156 fits sat on or near (base_beta, maternal titer / half-life / efficacy); sus_after_1 <= 1 is structural and kept
for _n, _b in (('log_titer_median', (0.0, np.log(60.0))), ('titer_gsd', (1.3, 6.0)), ('titer_half_life_days', (10.0, 70.0)), ('maternal_efficacy', (0.2, 0.99))): B.BOUNDS[B.PARAM_NAMES.index(_n)] = _b
SIG_LIT = np.array([0.61, 0.48, 0.33]); P_LIT = np.array([0.30, 0.28, 0.19]); MAT_LIT = 180.0; SD_SIGMA, SD_P, SD_MAT = 0.15, 0.10, 50.0
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)
POPSIZE, MAXITER = 15, 60; TAU = 60.0; TMAX = 800
D = pd.read_csv(HERE / 'mexico_city_gap_times.csv')
D['start'] = D['age'] - D['dt']; FIRST = D[D.num == 0]; REP = D[D.num >= 1]
G = lambda v, mu, sd: -0.5 * ((v - mu) / sd) ** 2
import cohort_bd_infnum_maternal as CM   # recovery-chain constants (identical in the age_binned cohort module)
GAM_S, GAM_A, OMEGA = 1 / CM.DUR_SYMP_DAYS, 1 / CM.DUR_ASYMP_DAYS, 1 / CM.WANING_MEAN_DAYS
GRID = np.arange(TMAX + 1.0)


def _chain(Q, p0, rate_idx, lam):
    """daily propagation of a sub-stochastic chain; returns survival S(t) and density f(t) = lam * p[rate_idx](t) on GRID"""
    E = expm(Q); p = np.array(p0, float); S = np.empty(TMAX + 1); f = np.empty(TMAX + 1)
    for k in range(TMAX + 1):
        S[k] = p.sum(); f[k] = lam * p[rate_idx]; p = p @ E
    return S, f


def first_chain(mat_mean, lam):
    r = CM.N_MAT_STAGES / mat_mean; n = 7; Q = np.zeros((n, n))
    for i in range(6): Q[i, i] = -r; Q[i, i + 1] = r
    Q[6, 6] = -lam; p0 = np.zeros(n); p0[0] = 1.0; return _chain(Q, p0, 6, lam)


def repeat_chain(lam):
    Q = np.zeros((4, 4)); Q[0, 0] = -GAM_S; Q[0, 1] = GAM_S; Q[1, 1] = -GAM_A; Q[1, 2] = GAM_A; Q[2, 2] = -OMEGA; Q[2, 3] = OMEGA; Q[3, 3] = -lam
    return _chain(Q, [1.0, 0.0, 0.0, 0.0], 3, lam)


def foi_of(p):
    Y = B.simulate_age(p, n_agents=40_000, years=60, n_eval=400).y[:, -1].reshape(B.N_AGE_BINS, B.N_STATE)
    return B.N_CONTACTS * p.base_beta * (Y[:, B.IDX_IS].sum() + 0.1 * Y[:, B.IDX_IA].sum()) / Y.sum()


def p_diarrhea(sym, num, age):
    if MODEL == 'infnum': return np.array([sym[min(int(j), 2)] for j in num])
    return np.where(age < 182.625, sym['<6m'], np.where(age < 365.25, sym['6-11m'], sym['12plus']))


def loglik(x, parts=False):
    p, sym = B.params_from_vec(np.asarray(x, float)); lam = foi_of(p)
    S0, f0 = first_chain(p.mat_mean_duration, lam); ev = FIRST.infect.values == 1; a = FIRST.age.values
    ll_first = float(np.sum(np.log(np.maximum(np.interp(a[ev], GRID, f0), 1e-300))) + np.sum(np.log(np.maximum(np.interp(a[~ev], GRID, S0), 1e-300))))
    ll_rep = 0.0; sig = np.asarray(p.sigma)
    for j in sorted(REP.num.unique()):
        r = REP[REP.num == j]; S, f = repeat_chain(lam * sig[min(int(j), 3)]); S60 = np.interp(TAU, GRID, S); keep = r.dt.values >= TAU; r = r[keep]; e = r.infect.values == 1; dt = r.dt.values
        ll_rep += float(np.sum(np.log(np.maximum(np.interp(dt[e], GRID, f), 1e-300)) - np.log(S60)) + np.sum(np.log(np.maximum(np.interp(dt[~e], GRID, S), 1e-300)) - np.log(S60)))
    inf = D[D.infect == 1]; pd_ = np.clip(p_diarrhea(sym, inf.num.values, inf.age.values), 1e-6, 1 - 1e-6); ll_d = float(np.sum(np.where(inf.D.values == 1, np.log(pd_), np.log(1 - pd_))))
    tot = ll_first + ll_rep + ll_d
    return (tot, ll_first, ll_rep, ll_d, lam, p) if parts else tot


def log_prior(xb):
    if not PRIOR: return 0.0
    p, sym = B.params_from_vec(np.asarray(xb, float)); sg = np.asarray(p.sigma)[1:]
    lp = sum(G(sg[i], SIG_LIT[i], SD_SIGMA) for i in range(3)) + G(p.mat_mean_duration, MAT_LIT, SD_MAT)
    if MODEL == 'infnum': lp += sum(G(float(sym[i]), P_LIT[i], SD_P) for i in range(3))
    return float(lp)


sys.path.insert(0, str(EXPS / '163_counterfactual_ve'))
import cf_ve as F
F.RATES['mexico'] = (BIRTH, DEATH); F.M_FIX = 1.0; ANCHOR, ANCHOR_SD, A_TAKE, A_DOSES, A_WIN = 0.70, 0.097, 0.6, [60.0, 120.0], (4.44, 12.0)
NOANCHOR = bool(os.environ.get('NOANCHOR'))
if os.environ.get('SUS1'): B.BOUNDS[B.PARAM_NAMES.index('sus_after_1')] = (float(os.environ['SUS1']), float(os.environ['SUS1']) + 1e-6)   # diagnostic: fix sus_after_1


def anchor_ve(x):
    bp = dict(zip(B.PARAM_NAMES, [float(v) for v in x]))
    spec = dict(p_age={'<6m': bp['p_symp_age_0_6'], '6-11m': bp['p_symp_age_6_11'], '12plus': bp['p_symp_age_12plus']}, order_mult=[1.0, 1.0, 1.0]) if MODEL == 'agebinned' else dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']])
    res = F.solve_arms(bp, spec, 'mexico', A_TAKE, A_DOSES)
    if not res.get('feasible'): return float('nan')
    return float(F.measures(res, windows=[], extra_windows=[A_WIN])['windows'][f'{A_WIN[0]}-{A_WIN[1]}']['ve_det'])


def anchor_ll(x):
    if NOANCHOR: return 0.0
    v = anchor_ve(x); return -50.0 if not np.isfinite(v) else -0.5 * ((v - ANCHOR) / ANCHOR_SD) ** 2


def objective(x):
    try: ll = loglik(x) + anchor_ll(x)
    except Exception: return 1e6
    if not np.isfinite(ll): return 1e6
    return -(ll + log_prior(x))


class _Neg:
    def __call__(self, x): return objective(x)


def warm_starts():
    """exp156 best fit of the same structure/prior flag first (its parameters are inside the widened bounds), then the exp147/148/152 cohort fits."""
    out = []
    for f in (EXPS / f"159_mexico_wide_bounds/outputs/fits_mexico_{MODEL}_{os.environ['MX_PRIOR']}.jsonl", EXPS / ('147_infnum_literature_priors_cohort/outputs/fits_bangladesh_cohort_infnum_litprior.jsonl' if MODEL == 'infnum' else '152_agebinned_literature_priors/outputs/fits_bd_cohort_agebinned_litprior.jsonl'),
              EXPS / ('148_india_cohort_infnum_litprior/outputs/fits_india_cohort_infnum_litprior.jsonl' if MODEL == 'infnum' else '152_agebinned_literature_priors/outputs/fits_india_cohort_agebinned_litprior.jsonl')):
        if f.exists():
            rows = sorted((json.loads(l) for l in open(f)), key=lambda r: -r['objective'])
            for r in rows[:2]: out.append(dict(r['best_params']))
    return out


if __name__ == '__main__':
    seed = int(sys.argv[3]); names = B.PARAM_NAMES; bounds = list(B.BOUNDS); LO = np.array([b[0] for b in bounds]); HI = np.array([b[1] for b in bounds])
    smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40)); popsize = 2 if smoke else POPSIZE
    print(f'=== exp178 mexico {MODEL} {os.environ["MX_PRIOR"]} seed={seed} popsize={popsize} workers={workers}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); n = len(bounds); npop = max(popsize * n, 5); init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    for i, w in enumerate(warm_starts()[:npop]): init[i] = np.clip(np.array([w.get(nm, 0.5 * (lo + hi)) for nm, (lo, hi) in zip(names, bounds)], float), LO, HI)
    res = differential_evolution(_Neg(), bounds, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init, workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = np.array(res.x, float); tot, l1, l2, l3, lam, p = loglik(x, parts=True); lp = log_prior(x); ave = anchor_ve(x); _, sym = B.params_from_vec(x); sym_l = [float(v) for v in (sym if MODEL == 'infnum' else sym.values())]
    print(f'mexico {MODEL} {os.environ["MX_PRIOR"]} seed {seed}: loglik={tot:.2f} (first {l1:.2f}, repeat {l2:.2f}, diarrhea {l3:.2f}) prior={lp:.2f} anchorVE={ave:.3f} sigma={np.round(p.sigma, 2).tolist()} sym={np.round(sym_l, 2).tolist()} mat={p.mat_mean_duration:.0f}d beta={p.base_beta:.3f} foi/yr={lam * 365.25:.2f} nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'fits_mexico_{MODEL}_{os.environ["MX_PRIOR"]}.jsonl').open('a') as f:
        f.write(json.dumps(dict(model=MODEL, prior=PRIOR, seed=seed, birth_per_1000=BIRTH, death_per_1000=DEATH, loglik=tot, ll_first=l1, ll_repeat=l2, ll_diarrhea=l3, log_prior=lp, anchor_ve=ave, anchor_ll=anchor_ll(x), objective=tot + lp + anchor_ll(x), foi_per_day=lam, mat_mean_d=p.mat_mean_duration, base_beta=p.base_beta, sigma=np.asarray(p.sigma).tolist(),
                                sym=sym_l, best_params=dict(zip(names, [float(v) for v in x])), nit=int(res.nit), nfev=int(res.nfev), wall_s=time.time() - t0)) + '\n')
