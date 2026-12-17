"""Exp 187: Bangladesh profile fits. Usage: profile_fit.py <param|take> <grid_index>. param in {sus_after_1, sus_r2, sus_r3, p_symp_order2}: fix it at its 7-point grid value at course take TAKE (env, default 0.6) and refit the other 11 parameters (DE, warm start at outputs/map_start.json). param == take (stage 0): refit all 12 parameters at take = TAKE_GRID[grid_index]. Env: WORKERS, MAXITER (40), POP (15), TAKE. Appends to outputs/profile_fits_{stage0|take<TAKE>}.jsonl."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np
from scipy.optimize import differential_evolution
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
PARAM = sys.argv[1]; GI = int(sys.argv[2]); TAKE_GRID = [0.6, 0.75, 0.9, 0.985]
TAKE = TAKE_GRID[GI] if PARAM == 'take' else float(os.environ.get('TAKE', 0.6))
os.environ['SITE'] = 'bangladesh'; os.environ['FIXTAKE'] = str(TAKE)
_s = importlib.util.spec_from_file_location('mcmc183', EXPS / '183_india_cohort_mcmc_take_fixed/mcmc.py'); M = importlib.util.module_from_spec(_s); sys.modules['mcmc183'] = M; _s.loader.exec_module(M)
NAMES = M.NAMES; LO, HI = M.LO, M.HI; D = len(NAMES)
J = None if PARAM == 'take' else NAMES.index(PARAM); FREE = [k for k in range(D - 1) if k != J]; VAL = None if J is None else float(np.linspace(LO[J], HI[J], 7)[GI])


def full(z):
    x = np.zeros(D); x[FREE] = z; x[-1] = TAKE
    if J is not None: x[J] = VAL
    return x


def neg(z):
    v = M.logp(full(z), 'flat'); return 1e6 if not np.isfinite(v) else -v


if __name__ == '__main__':
    x0 = np.array(json.load(open(HERE / 'outputs/map_start.json'))['x']); span = (HI - LO)[FREE]; rng = np.random.default_rng(1870 + (0 if J is None else 10 * J) + GI)
    z0 = x0[FREE].copy()
    if J is not None: pass
    npop = int(os.environ.get('POP', 15)) * len(FREE); init = np.clip(z0 + 0.05 * span * rng.standard_normal((npop, len(FREE))), LO[FREE] + 1e-6 * span, HI[FREE] - 1e-6 * span); init[0] = np.clip(z0, LO[FREE], HI[FREE])
    t0 = time.time(); r = differential_evolution(neg, list(zip(LO[FREE], HI[FREE])), init=init, maxiter=int(os.environ.get('MAXITER', 40)), tol=1e-8, seed=1870 + GI, workers=int(os.environ.get('WORKERS', 12)), updating='deferred', polish=False)
    x = full(r.x); res = M.B.composite_logL(x)
    rec = dict(param=PARAM, grid_index=GI, value=VAL if VAL is not None else TAKE, take=TAKE, logp=float(-r.fun), joint_logL=float(res[0]), nh_logL=float(res[1]), ve_y1=float(res[2]), ve_y2=float(res[3]), x=[float(v) for v in x], names=NAMES, nit=int(r.nit), nfev=int(r.nfev), wall_s=time.time() - t0)
    out = 'profile_fits_stage0.jsonl' if PARAM == 'take' else f'profile_fits_take{TAKE}.jsonl'
    with open(HERE / 'outputs' / out, 'a') as f: f.write(json.dumps(rec) + '\n')
    print(PARAM, GI, rec['value'], 'take', TAKE, 'logp', round(rec['logp'], 2), 've', round(rec['ve_y1'], 3), round(rec['ve_y2'], 3), f"{rec['wall_s']:.0f}s", flush=True)
