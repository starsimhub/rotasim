"""Exp 146: infnum fitted to the pooled Hasso hospital case-age curve of one country with the site's existing VE anchor (exp141 Bangladesh PROVIDE two-window, take fixed 0.7; exp132 India TN anchor, take free;
exp127 Malawi ITS anchor, take 0.6) PLUS literature-centred Gaussian priors (AK, 2026-11-12): sigma after 1/2/3 infections 0.61/0.48/0.33 (sd 0.15), P(symptomatic | infection) by order 0.30/0.28/0.19 (sd 0.10; 3rd+ uses the mean of
0.18 and 0.21), maternal protection mean duration 180 d (sd 50 d). base_beta upper bound widened to 6.0 (lower 0.02). The case-age log-likelihood is scaled by min(1, N_EFF/N) with N_EFF = 1000 pseudo-cases
(Bangladesh 7,296 -> factor 0.137; India 930 and Malawi 806 unscaled), because Table S2 curves are smoothed (exp124 obs. 5). Usage: run_one_fit.py <bangladesh|india|malawi> <seed>.  Env: WORKERS, SMOKE=1, OUT_OVERRIDE, N_EFF, SD_SIGMA, SD_P, SD_MAT."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
COUNTRY = sys.argv[1] if __name__ == '__main__' else os.environ['HASSO_COUNTRY']   # spawned pool workers re-import without argv; the parent's env is inherited
os.environ['HASSO_COUNTRY'] = COUNTRY
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
def _imp(name, path):
    sys.path.insert(0, str(pathlib.Path(path).parent)); s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
HOST = dict(bangladesh='141_bangladesh_hasso_provide_anchor', india='132_india_hasso_tn_anchor', malawi='127_malawi_hasso_its_anchor')[COUNTRY]
if COUNTRY == 'malawi': FIT = None; B = _imp('exp146_B', EXPS / HOST / 'run_one_seed_uk.py')
else: FIT = _imp('exp146_fit', EXPS / HOST / 'run_one_fit.py'); B = FIT.B
B.BASE_BOUNDS[0] = (np.log(0.02), np.log(6.0))
M = 0.43; SIG_LIT = np.array([0.61, 0.48, 0.33]); P_LIT = np.array([0.30, 0.28, 0.19]); MAT_LIT = 180.0
SD_SIGMA, SD_P, SD_MAT = (float(os.environ.get(k, d)) for k, d in (('SD_SIGMA', 0.15), ('SD_P', 0.10), ('SD_MAT', 50.0)))
N_EFF = float(os.environ.get('N_EFF', 1000.0)); N_TOT = float(B._tgt['positives'].sum()); SCALE = min(1.0, N_EFF / N_TOT)
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)
POPSIZE, MAXITER = (12, 80) if COUNTRY == 'malawi' else (25, 150)
G = lambda v, mu, sd: -0.5 * ((v - mu) / sd) ** 2


def log_prior(xb):
    p, (p_age, om) = B.params_from_vec(xb, 'infnum'); sg = np.asarray(p.sigma)[1:]; om = np.asarray(om, float)
    return float(sum(G(sg[i], SIG_LIT[i], SD_SIGMA) for i in range(3)) + sum(G(om[i], P_LIT[i], SD_P) for i in range(3)) + G(p.mat_mean_duration, MAT_LIT, SD_MAT))


def base(x):
    """-> (joint without prior, case-age logL (unscaled), extras dict). x includes the take for India."""
    x = np.asarray(x, float)
    if COUNTRY == 'malawi':
        joint, nh, ve, pU = B.composite_logL(x, 'its', 'infnum', M); return joint, nh, dict(ve=ve, p_U=pU, T=B.ITS_TAKE)
    joint, nh, ve1, ve2, T, p_U, t_ll, l1, l2 = FIT.evaluate(x, 'litprior', 'infnum'); return joint, nh, dict(ve1=ve1, ve2=ve2, p_U=p_U, T=T)


def objective(x):
    x = np.asarray(x, float); joint, nh, ex = base(x)
    if joint <= -1e5: return 1e6
    xb = x[:-1] if COUNTRY == 'india' else x
    return -(joint - (1 - SCALE) * nh + log_prior(xb))


class _Neg:
    def __call__(self, x): return objective(x)


def warm_starts(names, bounds):
    pre = {'bangladesh': EXPS / '141_bangladesh_hasso_provide_anchor/outputs/fits_bangladesh_infnum_provide.jsonl', 'india': EXPS / '132_india_hasso_tn_anchor/outputs/fits_india_infnum_tn.jsonl',
           'malawi': EXPS / '127_malawi_hasso_its_anchor/outputs/fits_malawi_infnum_its.jsonl'}[COUNTRY]
    rows = sorted((json.loads(l) for l in open(pre)), key=lambda r: -r['joint_logL']); out = []
    for r in rows[:3]:
        v = {n: r['best_params'][n] for n in names if n in r['best_params']}
        out.append(v)
        w = dict(v); w.update(sus_after_1=0.61, sus_r2=0.48 / 0.61, sus_r3=0.33 / 0.48, p_symp_order1=0.30, p_symp_order2=0.28, p_symp_order3plus=0.19); out.append(w)
    return out


if __name__ == '__main__':
    seed = int(sys.argv[2]); names, bounds = B.names_bounds('infnum'); bounds = list(bounds)
    allnames = names + (['course_take'] if COUNTRY == 'india' else [])
    if COUNTRY == 'india': bounds = bounds + [FIT.T_BOUNDS]
    LO = np.array([b[0] for b in bounds]); HI = np.array([b[1] for b in bounds]); smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40)); popsize = 2 if smoke else POPSIZE
    print(f'=== exp146 {COUNTRY} infnum litprior seed={seed} popsize={popsize} workers={workers} scale={SCALE:.3f}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); n = len(bounds); npop = max(popsize * n, 5); init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    for i, w in enumerate(warm_starts(allnames, bounds)[:npop]):
        vec = np.array([w.get(nm, 0.5 * (lo + hi)) for nm, (lo, hi) in zip(allnames, bounds)], float); init[i] = np.clip(vec, LO, HI)
    res = differential_evolution(_Neg(), bounds, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init, workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = np.array(res.x, float); joint, nh, ex = base(x); xb = x[:-1] if COUNTRY == 'india' else x; lp = log_prior(xb); p, (p_age, om) = B.params_from_vec(xb, 'infnum')
    print(f'{COUNTRY} infnum litprior seed {seed}: obj={joint - (1 - SCALE) * nh + lp:.2f} nh={nh:.2f} prior={lp:.2f} sigma={np.round(p.sigma, 2).tolist()} p={np.round(om, 2).tolist()} mat={p.mat_mean_duration:.0f}d beta={p.base_beta:.2f} {ex} nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'fits_{COUNTRY}_infnum_litprior.jsonl').open('a') as f:
        f.write(json.dumps(dict(country=COUNTRY, seed=seed, scale=SCALE, joint_noprior=joint, nh_logL=nh, log_prior=lp, objective=joint - (1 - SCALE) * nh + lp, extras=ex, mat_mean_d=p.mat_mean_duration, base_beta=p.base_beta,
                                sigma=np.asarray(p.sigma).tolist(), order_mult=list(map(float, om)), best_params=dict(zip(allnames, x)), nit=int(res.nit), nfev=int(res.nfev), wall_s=time.time() - t0)) + '\n')
