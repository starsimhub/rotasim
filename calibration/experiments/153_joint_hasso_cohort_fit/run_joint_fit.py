"""Exp 153: JOINT fit of the birth-cohort data and the Hasso hospital case-age curve of the same country (Bangladesh: MAL-ED + Hasso Bangladesh; India: Vellore + Hasso India).
Objective = cohort composite (symptomatic IR by age, repeat fraction, first-infection times, VE anchor, take prior; as exp147/148/152) + SCALE_H * Hasso case-age multinomial log-likelihood + the exp146/152 literature priors.
The Hasso VE anchor is not added (the cohort anchor is the same one). Hasso weight: SCALE_H = W * min(1, N_EFF/N) (N_EFF = 1000 pseudo-cases; Bangladesh N = 7,296; India 930); W from env HASSO_W (default 1).
Variants: shared = one base_beta for both data sets; sepfoi = immunity/maternal/symptom parameters shared, separate base_beta for the Hasso data (extra parameter log_base_beta_hasso).
Models: infnum (priors on sigma, P(symptomatic) by order, maternal) | agebinned (priors on sigma and maternal only, free age weights). Usage: run_joint_fit.py <bangladesh|india> <infnum|agebinned> <shared|sepfoi> <seed>.
Env: WORKERS, SMOKE=1, OUT_OVERRIDE, HASSO_W, N_EFF."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
if __name__ == '__main__': os.environ['J_SITE'], os.environ['J_MODEL'], os.environ['J_VARIANT'] = sys.argv[1:4]   # spawned pool workers re-import without argv
SITE, MODEL, VARIANT = os.environ['J_SITE'], os.environ['J_MODEL'], os.environ['J_VARIANT']
os.environ['HASSO_COUNTRY'] = SITE
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; E102 = EXPS / '102_india_bangladesh_maternal_vaccine_interaction'
def imp(name, path):
    sys.path.insert(0, str(pathlib.Path(path).parent)); s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
sys.path.insert(0, str(E102))
H = imp('j_hasso', EXPS / {'bangladesh': '141_bangladesh_hasso_provide_anchor', 'india': '132_india_hasso_tn_anchor'}[SITE] / 'run_one_seed_uk.py')
C = imp('j_cohort', {('bangladesh', 'infnum'): E102 / 'run_one_seed_bd_infnum_freetake.py', ('bangladesh', 'agebinned'): E102 / 'run_one_seed_bd_age_binned_freetake.py',
                     ('india', 'infnum'): EXPS / '148_india_cohort_infnum_litprior/run_one_seed_india_infnum.py', ('india', 'agebinned'): EXPS / '152_agebinned_literature_priors/run_one_seed_india_age_binned.py'}[(SITE, MODEL)])
HM = {'infnum': 'infnum', 'agebinned': 'agebinned'}[MODEL]
H.BASE_BOUNDS[0] = (np.log(0.02), np.log(6.0)); C.BOUNDS[0] = (np.log(0.05), np.log(6.0))
assert H.names_bounds(HM)[0] == C.PARAM_NAMES
SIG_LIT = np.array([0.61, 0.48, 0.33]); P_LIT = np.array([0.30, 0.28, 0.19]); MAT_LIT = 180.0
SD_SIGMA, SD_P, SD_MAT = 0.15, 0.10, 50.0
N_EFF = float(os.environ.get('N_EFF', 1000.0)); N_TOT = float(H.BIN_POS.sum()); W = float(os.environ.get('HASSO_W', 1.0)); SCALE_H = W * min(1.0, N_EFF / N_TOT)
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)
POPSIZE, MAXITER = 15, 60
G = lambda v, mu, sd: -0.5 * ((v - mu) / sd) ** 2
NAMES = C.PARAM_NAMES + ['course_take'] + (['log_base_beta_hasso'] if VARIANT == 'sepfoi' else [])
BOUNDS = list(C.BOUNDS) + [(C.T_FLOOR, 0.99)] + ([(np.log(0.02), np.log(6.0))] if VARIANT == 'sepfoi' else [])


def log_prior(xc):
    p, sym = C.params_from_vec(np.asarray(xc, float)); sg = np.asarray(p.sigma)[1:]
    lp = sum(G(sg[i], SIG_LIT[i], SD_SIGMA) for i in range(3)) + G(p.mat_mean_duration, MAT_LIT, SD_MAT)
    if MODEL == 'infnum': lp += sum(G(float(sym[i]), P_LIT[i], SD_P) for i in range(3))
    return float(lp)


def hasso_nh(xh):
    """Hasso case-age multinomial logL (unscaled) for the cohort-ordered parameter vector xh (13/12 names of C.PARAM_NAMES)."""
    p, (p_age, om) = H.params_from_vec(np.asarray(xh, float), HM)
    Y = H.simulate_age(p, n_agents=40_000, years=60, n_eval=400).y[:, -1].reshape(H.N_AGE_BINS, H.N_STATE)
    foi = H.N_CONTACTS * p.base_beta * (Y[:, H.IDX_IS].sum() + 0.1 * Y[:, H.IDX_IA].sum()) / Y.sum()
    cp = H.CohortParams(foi_eq=foi, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, p_symp_age=p_age, order_mult=om)
    au, cu = H.cum_symp_curve(H.simulate_cohort(cp, max_age_months=H.MAX_AGE_MONTHS, n_eval=1200))
    mass = np.clip(np.interp(H.BIN_HI, au, cu) - np.interp(H.BIN_LO, au, cu), 1e-12, None)
    return float(np.sum(H.BIN_POS * np.log(mass / mass.sum())))


def evaluate(x):
    """-> (total without priors, cohort composite, hasso nh unscaled, cohort VE tuple)"""
    x = np.asarray(x, float); xc = x[:len(C.PARAM_NAMES) + 1]
    rc = C.composite_logL(xc)
    if rc[0] <= -1e5: return -1e6, -1e6, -1e6, ()
    xh = list(x[:len(C.PARAM_NAMES)])
    if VARIANT == 'sepfoi': xh[0] = x[-1]
    try: nh = hasso_nh(xh)
    except Exception: return -1e6, -1e6, -1e6, ()
    return rc[0] + SCALE_H * nh, rc[0], nh, tuple(rc[2:])


def objective(x):
    r = evaluate(x)
    if r[0] <= -1e5: return 1e6
    return -(r[0] + log_prior(np.asarray(x, float)[:len(C.PARAM_NAMES)]))


class _Neg:
    def __call__(self, x): return objective(x)


def _rows(path, key):
    return sorted((json.loads(l) for l in open(path)), key=lambda r: -r[key]) if pathlib.Path(path).exists() else []


def warm_starts():
    """cohort prior fits and Hasso prior fits of the same site/model (exp146-148 for infnum; exp152 for agebinned), each with the other's take/FOI filled in by the cohort fit's take."""
    sfx = 'infnum' if MODEL == 'infnum' else 'agebinned'
    if SITE == 'bangladesh': cohort = _rows(EXPS / (f'147_infnum_literature_priors_cohort/outputs/fits_bangladesh_cohort_infnum_litprior.jsonl' if MODEL == 'infnum' else '152_agebinned_literature_priors/outputs/fits_bd_cohort_agebinned_litprior.jsonl'), 'objective')
    else: cohort = _rows(EXPS / (f'148_india_cohort_infnum_litprior/outputs/fits_india_cohort_infnum_litprior.jsonl' if MODEL == 'infnum' else '152_agebinned_literature_priors/outputs/fits_india_cohort_agebinned_litprior.jsonl'), 'objective')
    hasso = _rows(EXPS / f'{"146_infnum" if MODEL == "infnum" else "152_agebinned"}_literature_priors{"_hasso" if MODEL == "infnum" else ""}/outputs/fits_{SITE}_{sfx}_litprior.jsonl', 'objective')
    out = []
    tk = cohort[0]['course_take'] if cohort else 0.7
    for r in cohort[:2]: v = dict(r['best_params']); out.append(v)
    for r in hasso[:2]:
        v = dict(r['best_params']); v['course_take'] = tk; out.append(v)
    for v in list(out):
        if VARIANT == 'sepfoi':
            h = hasso[0]['best_params']['log_base_beta'] if hasso else 0.5; v = dict(v); v['log_base_beta_hasso'] = h; out.append(v)
    if VARIANT == 'sepfoi':   # a superset of the shared model: start from the best shared joint fit of the same site/model (Hasso FOI = cohort FOI)
        for r in _rows(OUT_DIR / f'fits_{SITE}_{MODEL}_shared.jsonl', 'objective')[:2]:
            v = dict(r['best_params']); v['log_base_beta_hasso'] = v['log_base_beta']; out.insert(0, v)
    for v in out:
        if 'log_base_beta_hasso' not in v and VARIANT == 'sepfoi': v['log_base_beta_hasso'] = hasso[0]['best_params']['log_base_beta'] if hasso else 0.5
    return out


if __name__ == '__main__':
    seed = int(sys.argv[4]); LO = np.array([b[0] for b in BOUNDS]); HI = np.array([b[1] for b in BOUNDS]); smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40)); popsize = 2 if smoke else POPSIZE
    print(f'=== exp153 {SITE} {MODEL} {VARIANT} seed={seed} popsize={popsize} workers={workers} scale_hasso={SCALE_H:.3f}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); n = len(BOUNDS); npop = max(popsize * n, 5); init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    ws = warm_starts(); print(f'{len(ws)} warm starts', flush=True)
    for i, w in enumerate(ws[:npop]): init[i] = np.clip(np.array([w.get(nm, 0.5 * (lo + hi)) for nm, (lo, hi) in zip(NAMES, BOUNDS)], float), LO, HI)
    res = differential_evolution(_Neg(), BOUNDS, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init, workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = np.array(res.x, float); tot, coh, nh, ve = evaluate(x); lp = log_prior(x[:len(C.PARAM_NAMES)]); p, sym = C.params_from_vec(x[:len(C.PARAM_NAMES)])
    sym_l = [float(v) for v in (sym if MODEL == 'infnum' else sym.values())]
    print(f'{SITE} {MODEL} {VARIANT} seed {seed}: obj={tot + lp:.2f} cohort={coh:.2f} hasso_nh={nh:.2f} (x{SCALE_H:.3f}) prior={lp:.2f} sigma={np.round(p.sigma, 2).tolist()} sym={np.round(sym_l, 2).tolist()} mat={p.mat_mean_duration:.0f}d beta={p.base_beta:.3f}'
          f'{" beta_hasso=%.3f" % np.exp(x[-1]) if VARIANT == "sepfoi" else ""} ve={np.round(ve, 3).tolist()} T={x[len(C.PARAM_NAMES)]:.2f} nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'fits_{SITE}_{MODEL}_{VARIANT}.jsonl').open('a') as f:
        f.write(json.dumps(dict(site=SITE, model=MODEL, variant=VARIANT, seed=seed, hasso_w=W, scale_hasso=SCALE_H, objective=tot + lp, total_noprior=tot, cohort_composite=coh, hasso_nh=nh, log_prior=lp, ve=list(ve), course_take=float(x[len(C.PARAM_NAMES)]),
                                mat_mean_d=p.mat_mean_duration, base_beta=p.base_beta, base_beta_hasso=float(np.exp(x[-1])) if VARIANT == 'sepfoi' else p.base_beta, sigma=np.asarray(p.sigma).tolist(), sym=sym_l,
                                best_params=dict(zip(NAMES, [float(v) for v in x])), nit=int(res.nit), nfev=int(res.nfev), wall_s=time.time() - t0)) + '\n')
