"""Exp 162: Hasso infnum fits with a SEVERE-disease layer: the case-age curve and VE anchors see P(severe|infection) by order = P(symptomatic) x P(severe|symptomatic); published values fixed, everything else free; same setups as exp146/155 (case-age curve + site VE anchor).
Usage: run_fixed_hasso.py <bangladesh|india|malawi|guatemala> <free|vellore|velaz> <seed>.  Env: WORKERS, SMOKE=1, OUT_OVERRIDE, N_EFF, POPSIZE, MAXITER.
free   : no constraint (reference, same objective and bounds as the fixed variants; base_beta upper bound 6.0)
vellore: sigma after 1/2/3 = 0.61/0.48/0.33, P(symptomatic) by order 0.30/0.28/0.19, maternal mean duration 180 d (maternal efficacy solved per draw), 7 df
velaz  : sigma after 1/2/3 = 0.62/0.40/0.34 (Velazquez 1996 NEJM adjusted infection risk ratios, abstract), 3 df
gladsig: sigma after 1/2/3 = 0.61/0.48/0.33 (Gladstone 2011, Vellore) only, P(symptomatic) and maternal free, 3 df (added after the first runs, for a sigma-for-sigma comparison with velaz)
Objective = joint - (1 - SCALE) * case-age logL, as exp146 (SCALE = min(1, N_EFF/N) with N_EFF = 1000)."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
if __name__ == '__main__': os.environ['H_COUNTRY'], os.environ['H_VARIANT'] = sys.argv[1:3]   # spawned pool workers re-import without argv
COUNTRY, VARIANT = os.environ['H_COUNTRY'], os.environ['H_VARIANT']; assert COUNTRY in ('bangladesh', 'india', 'malawi', 'guatemala') and VARIANT in ('gsev', 'gsev_mat', 'vsev', 'gprod')
if VARIANT == 'vsev': sys.exit('vsev disabled: inputs were wrong (Lewnard Table 2 gives age-slope RRs, not P(severe|symptomatic) by order)')
os.environ['HASSO_COUNTRY'] = COUNTRY
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
def _imp(name, path):
    sys.path.insert(0, str(pathlib.Path(path).parent)); s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
HOST = dict(bangladesh='141_bangladesh_hasso_provide_anchor', india='132_india_hasso_tn_anchor', malawi='127_malawi_hasso_its_anchor', guatemala='155_guatemala_hasso_bolivia_anchor')[COUNTRY]
if COUNTRY == 'malawi': FIT = None; B = _imp('exp162_B', EXPS / HOST / 'run_one_seed_uk.py')
else: FIT = _imp('exp162_fit', EXPS / HOST / 'run_one_fit.py'); B = FIT.B
B.BASE_BOUNDS[0] = (np.log(0.02), np.log(6.0))
M = 0.43; MAT_LIT = 180.0
SIG = dict(gprod=None, gsev=(0.61, 0.48, 0.33), gsev_mat=(0.61, 0.48, 0.33), vsev=(0.62, 0.40, 0.34)).get(VARIANT)
# P(severe | infection) by order 1,2,3+ = P(symptomatic) x P(severe | symptomatic)
#  Gladstone 2011 (Vellore): 0.30,0.28,0.18 x 0.17,0.23,0.24 (order 3 values; order 4 would be 0.21 x 0.18 = 0.038)
#  Velazquez 1996 (Mexico City): observed diarrhea fraction per infection by order 0.396,0.158,0.179 (exp156 cohort file) x severe 0.56,0.07,0 (AK, from the paper; definition not yet checked)
P_SEV = dict(gprod=(0.30 * 0.17, 0.28 * 0.23, 0.18 * 0.24), gsev=(0.30 * 0.17, 0.28 * 0.23, 0.18 * 0.24), gsev_mat=(0.30 * 0.17, 0.28 * 0.23, 0.18 * 0.24), vsev=(0.396 * 0.56, 0.158 * 0.07, 0.0)).get(VARIANT)
N_EFF = float(os.environ.get('N_EFF', 1000.0)); N_TOT = float(B._tgt['positives'].sum()); SCALE = min(1.0, N_EFF / N_TOT)
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)
POPSIZE, MAXITER = (12, 80) if COUNTRY == 'malawi' else (25, 150)
POPSIZE = int(os.environ.get('POPSIZE', POPSIZE)); MAXITER = int(os.environ.get('MAXITER', MAXITER))
NAMES, BOUNDS = B.names_bounds('infnum'); NAMES = list(NAMES) + (['course_take'] if COUNTRY == 'india' else []); BOUNDS = list(BOUNDS) + ([FIT.T_BOUNDS] if COUNTRY == 'india' else [])
IDX = {n: i for i, n in enumerate(NAMES)}; EFF_LO, EFF_HI = BOUNDS[IDX['maternal_efficacy']]
FIXED = {}
if SIG: FIXED.update(sus_after_1=SIG[0], sus_r2=SIG[1] / SIG[0], sus_r3=SIG[2] / SIG[1])
FIXED.update(p_symp_order1=P_SEV[0], p_symp_order2=P_SEV[1], p_symp_order3plus=P_SEV[2])   # the model's order weights now ARE P(severe|infection)
FREE = [n for n in NAMES if n not in FIXED and not (VARIANT == 'gsev_mat' and n == 'maternal_efficacy')]
xb_of = lambda x: x[:-1] if COUNTRY == 'india' else x


def full_vector(z):
    """reduced free vector -> full vector (fixed values; maternal efficacy solved for 180 d in 'vellore'); None if infeasible"""
    x = np.zeros(len(NAMES)); x[[IDX[n] for n in FREE]] = z
    for n, v in FIXED.items(): x[IDX[n]] = v
    if VARIANT == 'gsev_mat':
        x[IDX['maternal_efficacy']] = 0.5; d0 = float(B.params_from_vec(xb_of(x), 'infnum')[0].mat_mean_duration); eff = 0.5 * MAT_LIT / d0
        if not (EFF_LO <= eff <= EFF_HI): return None
        x[IDX['maternal_efficacy']] = eff
    return x


def base(x):
    """-> (joint, case-age logL (unscaled), extras)"""
    x = np.asarray(x, float)
    if COUNTRY == 'malawi':
        joint, nh, ve, pU = B.composite_logL(x, 'its', 'infnum', M); return joint, nh, dict(ve=ve, p_U=pU, T=B.ITS_TAKE)
    joint, nh, ve1, ve2, T, p_U, t_ll, l1, l2 = FIT.evaluate(x, 'litprior', 'infnum'); return joint, nh, dict(ve1=ve1, ve2=ve2, p_U=p_U, T=T)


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
        out += [r['best_params'] for r in rows[:3]]
    return out


if __name__ == '__main__':
    seed = int(sys.argv[3]); smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40)); popsize = 2 if smoke else POPSIZE
    b = [BOUNDS[IDX[n]] for n in FREE]; LO = np.array([x[0] for x in b]); HI = np.array([x[1] for x in b]); n = len(FREE)
    print(f'=== exp162 {COUNTRY} {VARIANT} seed={seed} free={n} popsize={popsize} workers={workers} scale={SCALE:.3f}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); npop = max(popsize * n, 5); init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    for i, w in enumerate(warm_starts()[:npop]):
        init[i] = np.clip([w.get(nm, 0.5 * (lo + hi)) for nm, (lo, hi) in zip(FREE, b)], LO, HI)
    feas = sum(objective(init[i]) < 1e5 for i in range(min(npop, 8))); print(f'feasible of first 8 starts: {feas} [{time.time() - t0:.0f}s]', flush=True)
    res = differential_evolution(_Neg(), b, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init, workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = full_vector(np.asarray(res.x, float)); assert x is not None; joint, nh, ex = base(x); xb = xb_of(x); p, (p_age, om) = B.params_from_vec(xb, 'infnum')
    obj = joint - (1 - SCALE) * nh
    print(f'{COUNTRY} {VARIANT} seed {seed}: obj={obj:.2f} joint={joint:.2f} nh={nh:.2f} sigma={np.round(p.sigma, 2).tolist()} p={np.round(om, 2).tolist()} mat={p.mat_mean_duration:.0f}d beta={p.base_beta:.2f} {ex} nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'fits_{COUNTRY}_{VARIANT}.jsonl').open('a') as f:
        f.write(json.dumps(dict(country=COUNTRY, variant=VARIANT, seed=seed, scale=SCALE, objective=obj, joint=joint, nh_logL=nh, extras=ex, mat_mean_d=float(p.mat_mean_duration), base_beta=float(p.base_beta),
                                sigma=np.asarray(p.sigma).tolist(), order_mult=[float(v) for v in om], best_params=dict(zip(NAMES, [float(v) for v in x])), nit=int(res.nit), nfev=int(res.nfev), wall_s=time.time() - t0)) + '\n')
