"""Exp 147: Bangladesh (MAL-ED) birth-cohort infnum fit of exp102 (bd_infnum_freetake: symptomatic IR by age, repeat fraction, first-infection times, PROVIDE two-window VE anchor, course take free with the exp102 prior)
PLUS the exp146 literature-centred Gaussian priors on infection susceptibility (0.61/0.48/0.33, sd 0.15), P(symptomatic | infection) by order (0.30/0.28/0.19, sd 0.10) and maternal mean duration (180 d, sd 50 d).
base_beta upper bound widened from 1.5 to 6.0. No likelihood rescaling (cohort counts are real). Usage: run_one_fit.py <seed>.  Env: WORKERS, SMOKE=1, OUT_OVERRIDE, SD_SIGMA, SD_P, SD_MAT."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; E102 = EXPS / '102_india_bangladesh_maternal_vaccine_interaction'
sys.path.insert(0, str(E102))
_s = importlib.util.spec_from_file_location('exp147_bd', E102 / 'run_one_seed_bd_infnum_freetake.py'); B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)
B.BOUNDS[0] = (np.log(0.05), np.log(6.0))
SIG_LIT = np.array([0.61, 0.48, 0.33]); P_LIT = np.array([0.30, 0.28, 0.19]); MAT_LIT = 180.0
SD_SIGMA, SD_P, SD_MAT = (float(os.environ.get(k, d)) for k, d in (('SD_SIGMA', 0.15), ('SD_P', 0.10), ('SD_MAT', 50.0)))
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)
POPSIZE, MAXITER = 15, 60
G = lambda v, mu, sd: -0.5 * ((v - mu) / sd) ** 2


def log_prior(xb):
    p, om = B.params_from_vec(xb); sg = np.asarray(p.sigma)[1:]; om = np.asarray(om, float)
    return float(sum(G(sg[i], SIG_LIT[i], SD_SIGMA) for i in range(3)) + sum(G(om[i], P_LIT[i], SD_P) for i in range(3)) + G(p.mat_mean_duration, MAT_LIT, SD_MAT))


def objective(x):
    r = B.composite_logL(np.asarray(x, float))
    if r[0] <= -1e5: return 1e6
    return -(r[0] + log_prior(np.asarray(x, float)[:-1]))


class _Neg:
    def __call__(self, x): return objective(x)


def warm_starts():
    rows = sorted((json.loads(l) for l in open(E102 / 'outputs/seed_runs_bd_infnum_freetake.jsonl')), key=lambda r: -r['joint_logL']); out = []
    for r in rows[:4]:
        v = dict(r['best_params']); v['course_take'] = r['course_take']; out.append(v)
        w = dict(v); w.update(sus_after_1=0.61, sus_r2=0.48 / 0.61, sus_r3=0.33 / 0.48, p_symp_order1=0.30, p_symp_order2=0.28, p_symp_order3plus=0.19); out.append(w)
    return out


if __name__ == '__main__':
    seed = int(sys.argv[1]); names = B.PARAM_NAMES + ['course_take']; bounds = B.BOUNDS + [(B.T_FLOOR, 0.99)]
    LO = np.array([b[0] for b in bounds]); HI = np.array([b[1] for b in bounds]); smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40)); popsize = 2 if smoke else POPSIZE
    print(f'=== exp147 bangladesh cohort infnum litprior seed={seed} popsize={popsize} workers={workers}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); n = len(bounds); npop = max(popsize * n, 5); init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    for i, w in enumerate(warm_starts()[:npop]): init[i] = np.clip(np.array([w.get(nm, 0.5 * (lo + hi)) for nm, (lo, hi) in zip(names, bounds)], float), LO, HI)
    res = differential_evolution(_Neg(), bounds, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init, workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = np.array(res.x, float); r = B.composite_logL(x); lp = log_prior(x[:-1]); p, om = B.params_from_vec(x[:-1])
    print(f'bangladesh cohort infnum litprior seed {seed}: obj={r[0] + lp:.2f} nh={r[1]:.2f} prior={lp:.2f} sigma={np.round(p.sigma, 2).tolist()} p={np.round(om, 2).tolist()} mat={p.mat_mean_duration:.0f}d beta={p.base_beta:.2f} '
          f'VE1={r[2]:.3f} VE2={r[3]:.3f} T={x[-1]:.2f} nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / 'fits_bangladesh_cohort_infnum_litprior.jsonl').open('a') as f:
        f.write(json.dumps(dict(seed=seed, joint_noprior=r[0], nh_logL=r[1], ve1=r[2], ve2=r[3], log_prior=lp, objective=r[0] + lp, course_take=float(x[-1]), mat_mean_d=p.mat_mean_duration, base_beta=p.base_beta,
                                sigma=np.asarray(p.sigma).tolist(), order_mult=list(map(float, om)), best_params=dict(zip(names, x)), nit=int(res.nit), nfev=int(res.nfev), wall_s=time.time() - t0)) + '\n')
