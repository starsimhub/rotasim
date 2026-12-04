"""Exp 166: Hasso fits with a FIXED age shape on the symptom/severity weight (Lewnard 2018 Table 2 slope, RR per log-month), order multipliers and everything else free.
Model = infage (p_age(3 bins) x order multipliers). Variants: free (infage, reference) | vfirst (RR 0.86, Vellore first infection, Vesikari>=11) | mfirst (RR 0.56, Mexico City first infection) | vsteep (RR 0.38, Vellore second-infection slope; steep bracket).
Age factor f(a) = a^ln(RR) at representative ages 3 / 9 / 18 months; p_age(6-11m) and p_age(12+) = p_age(<6m) x f ratios (2 constraints); scale p_age(<6m) free.
Usage: run_agefix_hasso.py <bangladesh|india|malawi|guatemala> <free|vfirst|mfirst|vsteep> <seed>.  Env: WORKERS, SMOKE=1, OUT_OVERRIDE, N_EFF, POPSIZE, MAXITER.
Objective = joint - (1 - SCALE) * case-age logL, as exp166 (SCALE = min(1, N_EFF/N) with N_EFF = 1000).
"""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
if __name__ == '__main__': os.environ['H_COUNTRY'], os.environ['H_VARIANT'] = sys.argv[1:3]   # spawned pool workers re-import without argv
COUNTRY, VARIANT = os.environ['H_COUNTRY'], os.environ['H_VARIANT']; assert COUNTRY in ('bangladesh', 'india', 'malawi', 'guatemala') and VARIANT in ('free', 'vfirst', 'mfirst', 'vsteep')
os.environ['HASSO_COUNTRY'] = COUNTRY
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
def _imp(name, path):
    sys.path.insert(0, str(pathlib.Path(path).parent)); s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
HOST = dict(bangladesh='141_bangladesh_hasso_provide_anchor', india='132_india_hasso_tn_anchor', malawi='127_malawi_hasso_its_anchor', guatemala='155_guatemala_hasso_bolivia_anchor')[COUNTRY]
if COUNTRY == 'malawi': FIT = None; B = _imp('exp166_B', EXPS / HOST / 'run_one_seed_uk.py')
else: FIT = _imp('exp166_fit', EXPS / HOST / 'run_one_fit.py'); B = FIT.B
B.BASE_BOUNDS[0] = (np.log(0.02), np.log(6.0))
M = 0.43; MAT_LIT = 180.0
RR = dict(vfirst=0.86, mfirst=0.56, vsteep=0.38).get(VARIANT); AGES = (3.0, 9.0, 18.0)
RATIO = None if RR is None else [(a / AGES[0]) ** np.log(RR) for a in AGES[1:]]   # p_age(6-11m)/p_age(<6m), p_age(12+)/p_age(<6m)
N_EFF = float(os.environ.get('N_EFF', 1000.0)); N_TOT = float(B._tgt['positives'].sum()); SCALE = min(1.0, N_EFF / N_TOT)
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)
POPSIZE, MAXITER = (12, 80) if COUNTRY == 'malawi' else (25, 150)
POPSIZE = int(os.environ.get('POPSIZE', POPSIZE)); MAXITER = int(os.environ.get('MAXITER', MAXITER))
NAMES, BOUNDS = B.names_bounds('infage'); NAMES = list(NAMES) + (['course_take'] if COUNTRY == 'india' else []); BOUNDS = list(BOUNDS) + ([FIT.T_BOUNDS] if COUNTRY == 'india' else [])
IDX = {n: i for i, n in enumerate(NAMES)}; EFF_LO, EFF_HI = BOUNDS[IDX['maternal_efficacy']]
FIXED = {}; DEP = {} if RR is None else {'p_symp_age_6_11': ('p_symp_age_0_6', RATIO[0]), 'p_symp_age_12plus': ('p_symp_age_0_6', RATIO[1])}
FREE = [n for n in NAMES if n not in DEP]
xb_of = lambda x: x[:-1] if COUNTRY == 'india' else x


def full_vector(z):
    x = np.zeros(len(NAMES)); x[[IDX[n] for n in FREE]] = z
    for n, (src, r) in DEP.items(): x[IDX[n]] = x[IDX[src]] * r
    return x


def base(x):
    """-> (joint, case-age logL (unscaled), extras)"""
    x = np.asarray(x, float)
    if COUNTRY == 'malawi':
        joint, nh, ve, pU = B.composite_logL(x, 'its', 'infage', M); return joint, nh, dict(ve=ve, p_U=pU, T=B.ITS_TAKE)
    joint, nh, ve1, ve2, T, p_U, t_ll, l1, l2 = FIT.evaluate(x, 'litprior', 'infage'); return joint, nh, dict(ve1=ve1, ve2=ve2, p_U=p_U, T=T)


def objective(z):
    try:
        x = full_vector(np.asarray(z, float))
        if x is None: return 1e6
        joint, nh, ex = base(x)
    except Exception: return 1e6
    if joint <= -1e5 or not np.isfinite(joint): return 1e6
    return -(joint - (1 - SCALE) * nh)


class _Neg:
    def __call__(self, z): return objective(z)


def warm_starts():
    """previous fits of the same setup: exp146 / exp155 prior fits and the unconstrained anchored fits (exp141/132/127)"""
    srcs = {'bangladesh': ['141_bangladesh_hasso_provide_anchor/outputs/fits_bangladesh_infnum_provide.jsonl', '146_infnum_literature_priors_hasso/outputs/fits_bangladesh_infnum_litprior.jsonl'],
            'india': ['132_india_hasso_tn_anchor/outputs/fits_india_infnum_tn.jsonl', '146_infnum_literature_priors_hasso/outputs/fits_india_infnum_litprior.jsonl'],
            'malawi': ['127_malawi_hasso_its_anchor/outputs/fits_malawi_infnum_its.jsonl', '146_infnum_literature_priors_hasso/outputs/fits_malawi_infnum_litprior.jsonl'],
            'guatemala': ['155_guatemala_hasso_bolivia_anchor/outputs/fits_guatemala_infnum_litprior.jsonl']}[COUNTRY]
    out = []
    for s in srcs:
        rows = [json.loads(l) for l in open(EXPS / s)]; rows.sort(key=lambda r: -(r.get('joint_logL', r.get('objective', -1e9))))
        for r in rows[:3]:
            w = dict(r['best_params']); p1 = max(w['p_symp_order1'], 1e-3)   # infnum -> infage (monotone order multipliers capped at 1)
            for k in ('p_symp_age_0_6', 'p_symp_age_6_11', 'p_symp_age_12plus'): w[k] = p1
            w['symp_r2'] = min(1.0, w['p_symp_order2'] / p1); w['symp_r3'] = min(1.0, w['p_symp_order3plus'] / max(w['p_symp_order2'], 1e-3)); out.append(w)
    return out


if __name__ == '__main__':
    seed = int(sys.argv[3]); smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40)); popsize = 2 if smoke else POPSIZE
    b = [BOUNDS[IDX[n]] for n in FREE]; LO = np.array([x[0] for x in b]); HI = np.array([x[1] for x in b]); n = len(FREE)
    print(f'=== exp166 {COUNTRY} {VARIANT} seed={seed} free={n} popsize={popsize} workers={workers} scale={SCALE:.3f}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); npop = max(popsize * n, 5); init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    for i, w in enumerate(warm_starts()[:npop]):
        init[i] = np.clip([w.get(nm, 0.5 * (lo + hi)) for nm, (lo, hi) in zip(FREE, b)], LO, HI)
    feas = sum(objective(init[i]) < 1e5 for i in range(min(npop, 8))); print(f'feasible of first 8 starts: {feas} [{time.time() - t0:.0f}s]', flush=True)
    res = differential_evolution(_Neg(), b, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init, workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = full_vector(np.asarray(res.x, float)); assert x is not None; joint, nh, ex = base(x); xb = xb_of(x); p, (p_age, om) = B.params_from_vec(xb, 'infage')
    obj = joint - (1 - SCALE) * nh
    print(f'{COUNTRY} {VARIANT} seed {seed}: obj={obj:.2f} joint={joint:.2f} nh={nh:.2f} sigma={np.round(p.sigma, 2).tolist()} p_age={ {k: round(v, 3) for k, v in p_age.items()} } mult={np.round(om, 2).tolist()} mat={p.mat_mean_duration:.0f}d beta={p.base_beta:.2f} {ex} nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'fits_{COUNTRY}_{VARIANT}.jsonl').open('a') as f:
        f.write(json.dumps(dict(country=COUNTRY, variant=VARIANT, seed=seed, scale=SCALE, objective=obj, joint=joint, nh_logL=nh, extras=ex, mat_mean_d=float(p.mat_mean_duration), base_beta=float(p.base_beta),
                                sigma=np.asarray(p.sigma).tolist(), order_mult=[float(v) for v in om], p_symp_age={k: float(v) for k, v in p_age.items()}, ratio=RATIO, best_params=dict(zip(NAMES, [float(v) for v in x])), nit=int(res.nit), nfev=int(res.nfev), wall_s=time.time() - t0)) + '\n')
