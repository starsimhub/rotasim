"""Exp 160: Mexico City cohort fit with sigma and maternal duration (and for variant 'all' also infnum P(symptomatic)) held at the literature values; no priors; everything else free.
Usage: run_fixed_fit.py <infnum|agebinned> <sigmat|all> <seed>. Env: WORKERS, SMOKE=1, OUT_OVERRIDE. base_fit.py is the exp159 fit module (widened bounds)."""
import os, sys, json, time, pathlib
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
if __name__ == '__main__': os.environ['FX_MODEL'], os.environ['FX_VARIANT'] = sys.argv[1:3]   # spawned pool workers re-import without argv
MODEL, VARIANT = os.environ['FX_MODEL'], os.environ['FX_VARIANT']; assert MODEL in ('infnum', 'agebinned') and VARIANT in ('sigmat', 'all', 'velaz') and not (MODEL == 'agebinned' and VARIANT == 'all')
os.environ['MX_MODEL'], os.environ['MX_PRIOR'] = MODEL, 'noprior'
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import base_fit as F
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)
NAMES = list(F.B.PARAM_NAMES); BOUNDS = list(F.B.BOUNDS); IDX = {n: i for i, n in enumerate(NAMES)}
SIG_LIT = (0.61, 0.48, 0.33); P_LIT = (0.30, 0.28, 0.19); MAT_LIT = 180.0; EFF_LO, EFF_HI = BOUNDS[IDX['maternal_efficacy']]
SIG_VEL = (0.62, 0.40, 0.34)   # Velazquez 1996 NEJM adjusted infection risk ratios after 1, 2, 3 prior infections (abstract); variant 'velaz' fixes sigma here and leaves maternal duration free
SIG_FIX = SIG_VEL if VARIANT == 'velaz' else SIG_LIT
FIXED = {'sus_after_1': SIG_FIX[0], 'sus_r2': SIG_FIX[1] / SIG_FIX[0], 'sus_r3': SIG_FIX[2] / SIG_FIX[1]}
if MODEL == 'infnum' and VARIANT == 'all': FIXED.update(p_symp_order1=P_LIT[0], p_symp_order2=P_LIT[1], p_symp_order3plus=P_LIT[2])
FREE = [n for n in NAMES if n not in FIXED and (n != 'maternal_efficacy' or VARIANT == 'velaz')]; POPSIZE, MAXITER = 20, 80   # larger than exp159: only about 5% of random draws satisfy the maternal-efficacy constraint


def full_vector(z):
    """reduced free vector -> full parameter vector with the fixed values and the maternal efficacy that gives exactly MAT_LIT days; None if infeasible"""
    x = np.zeros(len(NAMES)); x[[IDX[n] for n in FREE]] = z
    for n, v in FIXED.items(): x[IDX[n]] = v
    if VARIANT == 'velaz': return x
    x[IDX['maternal_efficacy']] = 0.5; d0 = float(F.B.params_from_vec(x)[0].mat_mean_duration)
    eff = 0.5 * MAT_LIT / d0
    if not (EFF_LO <= eff <= EFF_HI): return None
    x[IDX['maternal_efficacy']] = eff; return x


def objective(z):
    try:
        x = full_vector(np.asarray(z, float))
        if x is None: return 1e6
        ll = F.loglik(x)
    except Exception: return 1e6
    return -ll if np.isfinite(ll) else 1e6


class _Neg:
    def __call__(self, z): return objective(z)


if __name__ == '__main__':
    seed = int(sys.argv[3]); smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40)); popsize = 2 if smoke else POPSIZE
    b = [BOUNDS[IDX[n]] for n in FREE]; LO = np.array([x[0] for x in b]); HI = np.array([x[1] for x in b]); n = len(FREE)
    print(f'=== exp160 mexico {MODEL} {VARIANT} seed={seed} free={n} popsize={popsize} workers={workers}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); npop = max(popsize * n, 5); init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    ref = [json.loads(l) for l in open(HERE.parent / f'159_mexico_wide_bounds/outputs/fits_mexico_{MODEL}_noprior.jsonl')]; wp = max(ref, key=lambda r: r['objective'])['best_params']
    init[0] = np.clip([wp[nm] for nm in FREE], LO, HI)   # exp159 best fit for the free parameters (the fixed ones are overridden)
    feas = sum(full_vector(init[i]) is not None for i in range(min(npop, 60))); print(f'feasible initial draws (first 60): {feas}', flush=True)
    res = differential_evolution(_Neg(), b, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init, workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = full_vector(np.asarray(res.x, float)); assert x is not None, 'no feasible solution found'
    tot, l1, l2, l3, lam, p = F.loglik(x, parts=True); _, sym = F.B.params_from_vec(x); sym_l = [float(v) for v in (sym if MODEL == 'infnum' else sym.values())]
    print(f'mexico {MODEL} {VARIANT} seed {seed}: loglik={tot:.2f} (first {l1:.2f}, repeat {l2:.2f}, diarrhea {l3:.2f}) sigma={np.round(p.sigma, 3).tolist()} sym={np.round(sym_l, 2).tolist()} mat={p.mat_mean_duration:.1f}d eff={x[IDX["maternal_efficacy"]]:.3f} beta={p.base_beta:.4f} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'fits_fixed_{MODEL}_{VARIANT}.jsonl').open('a') as f:
        f.write(json.dumps(dict(model=MODEL, variant=VARIANT, seed=seed, loglik=tot, ll_first=l1, ll_repeat=l2, ll_diarrhea=l3, foi_per_day=lam, mat_mean_d=float(p.mat_mean_duration), base_beta=float(p.base_beta), sigma=[float(v) for v in p.sigma],
                                sym=sym_l, best_params=dict(zip(NAMES, [float(v) for v in x])), nit=int(res.nit), nfev=int(res.nfev), wall_s=time.time() - t0)) + '\n')
