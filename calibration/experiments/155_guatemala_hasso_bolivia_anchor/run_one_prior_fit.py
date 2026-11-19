"""Exp 155: Guatemala Hasso case-age curve (91 pseudo-cases) fitted with the Bolivia two-window VE anchor (2-dose test-negative VE vs rotavirus hospital admission: 6-11 m 64% (34-80), >=12 m 72% (52-86); doses at 61/122 d; take fixed 0.7; m = 0.43) PLUS the exp146/152 literature priors on sigma and maternal duration (and, for infnum, on P(symptomatic) by order). base_beta bound 6.0. Usage: run_one_prior_fit.py <infnum|agebinned> <seed>. Env: WORKERS, SMOKE=1, OUT_OVERRIDE."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
COUNTRY = 'guatemala'; os.environ['HASSO_COUNTRY'] = COUNTRY
if __name__ == '__main__': os.environ['G_MODEL'] = sys.argv[1]   # spawned pool workers re-import without argv
MODEL = os.environ['G_MODEL']; assert MODEL in ('infnum', 'agebinned')
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
def _imp(name, path):
    sys.path.insert(0, str(pathlib.Path(path).parent)); s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
FIT = _imp('exp155_fit', HERE / 'run_one_fit.py'); B = FIT.B
B.BASE_BOUNDS[0] = (np.log(0.02), np.log(6.0))
M = 0.43; SIG_LIT = np.array([0.61, 0.48, 0.33]); P_LIT = np.array([0.30, 0.28, 0.19]); MAT_LIT = 180.0
SD_SIGMA, SD_P, SD_MAT = (float(os.environ.get(k, d)) for k, d in (('SD_SIGMA', 0.15), ('SD_P', 0.10), ('SD_MAT', 50.0)))
N_EFF = float(os.environ.get('N_EFF', 1000.0)); N_TOT = float(B._tgt['positives'].sum()); SCALE = min(1.0, N_EFF / N_TOT)
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)
POPSIZE, MAXITER = 25, 150
G = lambda v, mu, sd: -0.5 * ((v - mu) / sd) ** 2


def log_prior(xb):
    p, (p_age, om) = B.params_from_vec(xb, MODEL); sg = np.asarray(p.sigma)[1:]
    lp = sum(G(sg[i], SIG_LIT[i], SD_SIGMA) for i in range(3)) + G(p.mat_mean_duration, MAT_LIT, SD_MAT)
    if MODEL == 'infnum': lp += sum(G(float(om[i]), P_LIT[i], SD_P) for i in range(3))
    return float(lp)


def base(x):
    """-> (joint without prior, case-age logL (unscaled), extras dict). x includes the take for India."""
    x = np.asarray(x, float)
    joint, nh, ve1, ve2, T, p_U, t_ll, l1, l2 = FIT.evaluate(x, 'litprior', MODEL); return joint, nh, dict(ve1=ve1, ve2=ve2, p_U=p_U, T=T)


def objective(x):
    x = np.asarray(x, float); joint, nh, ex = base(x)
    if joint <= -1e5: return 1e6
    xb = x
    return -(joint - (1 - SCALE) * nh + log_prior(xb))


class _Neg:
    def __call__(self, x): return objective(x)


def warm_starts(names, bounds):
    """exp141 Bangladesh anchored fits of the same structure (the Hasso case-age shapes are close, exp154), each also with the literature values written in; infeasible starts at take 0.7 simply score -1e6."""
    rows = sorted((json.loads(l) for l in open(EXPS / f'141_bangladesh_hasso_provide_anchor/outputs/fits_bangladesh_{MODEL}_provide.jsonl')), key=lambda r: -r['joint_logL']); out = []
    for r in rows[:3]:
        v = {n: r['best_params'][n] for n in names if n in r['best_params']}; out.append(v)
        w = dict(v); w.update(sus_after_1=0.61, sus_r2=0.48 / 0.61, sus_r3=0.33 / 0.48)
        if MODEL == 'infnum': w.update(p_symp_order1=0.30, p_symp_order2=0.28, p_symp_order3plus=0.19)
        out.append(w)
    return out


if __name__ == '__main__':
    seed = int(sys.argv[2]); names, bounds = B.names_bounds(MODEL); bounds = list(bounds); allnames = names
    LO = np.array([b[0] for b in bounds]); HI = np.array([b[1] for b in bounds]); smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40)); popsize = 2 if smoke else POPSIZE
    print(f'=== exp155 {COUNTRY} {MODEL} litprior seed={seed} popsize={popsize} workers={workers} scale={SCALE:.3f}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); n = len(bounds); npop = max(popsize * n, 5); init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    for i, w in enumerate(warm_starts(allnames, bounds)[:npop]):
        vec = np.array([w.get(nm, 0.5 * (lo + hi)) for nm, (lo, hi) in zip(allnames, bounds)], float); init[i] = np.clip(vec, LO, HI)
    res = differential_evolution(_Neg(), bounds, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init, workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = np.array(res.x, float); joint, nh, ex = base(x); xb = x; lp = log_prior(xb); p, (p_age, om) = B.params_from_vec(xb, MODEL)
    sym_l = [float(v) for v in (om if MODEL == 'infnum' else p_age.values())]
    print(f'{COUNTRY} {MODEL} litprior seed {seed}: obj={joint - (1 - SCALE) * nh + lp:.2f} nh={nh:.2f} prior={lp:.2f} sigma={np.round(p.sigma, 2).tolist()} sym={np.round(sym_l, 2).tolist()} mat={p.mat_mean_duration:.0f}d beta={p.base_beta:.2f} {ex} nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'fits_{COUNTRY}_{MODEL}_litprior.jsonl').open('a') as f:
        f.write(json.dumps(dict(country=COUNTRY, birth_per_1000=B.BIRTH_RATE, death_per_1000=B.DEATH_RATE, seed=seed, scale=SCALE, joint_noprior=joint, nh_logL=nh, log_prior=lp, objective=joint - (1 - SCALE) * nh + lp, extras=ex, mat_mean_d=p.mat_mean_duration, base_beta=p.base_beta,
                                sigma=np.asarray(p.sigma).tolist(), order_mult=[float(v) for v in om] if MODEL == 'infnum' else None, age_weights=[float(v) for v in p_age.values()] if MODEL == 'agebinned' else None, best_params=dict(zip(allnames, x)), nit=int(res.nit), nfev=int(res.nfev), wall_s=time.time() - t0)) + '\n')
