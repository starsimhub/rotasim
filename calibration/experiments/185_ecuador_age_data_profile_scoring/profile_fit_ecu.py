"""Exp 185 stage 2: re-run an exp184 profile point with the Ecuador age terms added to the objective. Usage: profile_fit_ecu.py <param> <grid_index 0-6>. Fixes that parameter at the exp184 grid value, take at 0.6; refits the other 11 parameters plus c (log-multiplier on base_beta for the Ecuador transmission level) by differential evolution warm-started at the exp184 refit. Objective = exp148 cohort log-posterior (take 0.6) + Ecuador terms (stage1.py: RV-positive diarrhea Gaussian on the log scale in 3 groups, asymptomatic detection among non-diarrhea community controls, weighted binomial). Env: WORKERS, MAXITER (25), POP (8). Appends to outputs/profile_fits_ecu.jsonl."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np
from scipy.optimize import differential_evolution
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; os.environ.setdefault('FIXTAKE', '0.6')
def _imp(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
M = _imp('mcmc183', EXPS / '183_india_cohort_mcmc_take_fixed/mcmc.py'); S1 = _imp('stage1', HERE / 'stage1.py')
NAMES = M.NAMES; PARAM = sys.argv[1] if len(sys.argv) > 1 else 'sus_r2'; GI = int(sys.argv[2]) if len(sys.argv) > 2 else 0; J = NAMES.index(PARAM); TAKE = float(os.environ['FIXTAKE'])
LO, HI = M.LO, M.HI; FREE = [k for k in range(len(NAMES)) if k not in (J, len(NAMES) - 1)]; CB = (-2.0, 2.0)
F184 = [json.loads(l) for l in open(EXPS / '184_india_profile_likelihood_booster_ve/outputs/profile_fits.jsonl')]


def ecu_terms(x12, c):
    bp = dict(zip(S1.NAMES, x12)); spec = dict(p_age={'<6m': 1.0, '6-11m': 1.0, '12plus': 1.0}, order_mult=[bp['p_symp_order1'], bp['p_symp_order2'], bp['p_symp_order3plus']]); D = S1.D
    G = S1.model_groups(dict(bp=bp, spec=spec), bp['log_base_beta'] + c); tot = 0.0
    sd = [np.log(h / l) / 3.92 for l, h in zip(D['lo'], D['hi'])]
    for g in range(3):
        tot += -0.5 * ((np.log(max(G[g]['rvd'], 1e-9)) - np.log(D['rvd'][g] / 100)) / sd[g]) ** 2
        p = min(max(G[g]['asym'], 1e-6), 1 - 1e-6); n = D['eff'][g]; k = D['ctl'][g] / 100 * n; p0 = D['ctl'][g] / 100
        tot += (k * np.log(p) + (n - k) * np.log(1 - p)) - (k * np.log(p0) + (n - k) * np.log(1 - p0))
    return tot


def full(z): x = np.zeros(len(NAMES)); x[FREE] = z[:-1]; x[J] = VAL; x[-1] = TAKE; return x


def neg(z):
    x = full(z); c = z[-1]; lc = M.logp(x, 'flat')
    if not np.isfinite(lc): return 1e6
    try: le = ecu_terms(x[:12], c)
    except Exception: return 1e6
    return -(lc + le)


rec184 = [r for r in F184 if r['param'] == PARAM and r['grid_index'] == GI][0]; GRID = np.linspace(LO[J], HI[J], 7); VAL = float(GRID[GI])
if __name__ == '__main__':
    x0 = np.array(rec184['x']); c0 = 0.0
    try:
        import pandas as pd; sc = pd.read_csv(HERE / 'outputs/stage1_scores.csv'); c0 = float(sc[(sc.param == PARAM) & (np.isclose(sc.value, VAL, atol=1e-3))].beta_rescale_log.iloc[0])
    except Exception: pass
    lo = np.append(LO[FREE], CB[0]); hi = np.append(HI[FREE], CB[1]); span = hi - lo; z0 = np.append(x0[FREE], np.clip(c0, *CB)); rng = np.random.default_rng(1850 + 10 * J + GI)
    npop = int(os.environ.get('POP', 8)) * len(z0); init = np.clip(z0 + 0.05 * span * rng.standard_normal((npop, len(z0))), lo + 1e-6 * span, hi - 1e-6 * span); init[0] = np.clip(z0, lo, hi)
    t0 = time.time(); r = differential_evolution(neg, list(zip(lo, hi)), init=init, maxiter=int(os.environ.get('MAXITER', 25)), tol=1e-8, seed=1850 + GI, workers=int(os.environ.get('WORKERS', 12)), updating='deferred', polish=False)
    x = full(r.x); lc = M.logp(x, 'flat'); le = ecu_terms(x[:12], r.x[-1])
    rec = dict(param=PARAM, grid_index=GI, value=VAL, logp=float(lc), ll_ecu=float(le), total=float(lc + le), c=float(r.x[-1]), x=[float(v) for v in x], names=NAMES, nit=int(r.nit), nfev=int(r.nfev), wall_s=time.time() - t0)
    with open(HERE / 'outputs/profile_fits_ecu.jsonl', 'a') as f: f.write(json.dumps(rec) + '\n')
    print(PARAM, GI, VAL, 'cohort', round(lc, 2), 'ecu', round(le, 2), 'c', round(r.x[-1], 2), f"{rec['wall_s']:.0f}s", flush=True)
