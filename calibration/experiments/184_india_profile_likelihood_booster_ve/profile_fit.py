"""Exp 184: profile one parameter. Usage: profile_fit.py <param> <grid_index 0-6>. Fix that parameter at the grid value, take at 0.6, refit the other 11 with differential evolution (warm start around outputs/map_start.json). Env: WORKERS, MAXITER (default 40), POP (default 15). Appends one record to outputs/profile_fits.jsonl."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np
from scipy.optimize import differential_evolution
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
os.environ.setdefault('FIXTAKE', '0.6')
_s = importlib.util.spec_from_file_location('mcmc183', EXPS / '183_india_cohort_mcmc_take_fixed/mcmc.py'); M = importlib.util.module_from_spec(_s); sys.modules['mcmc183'] = M; _s.loader.exec_module(M)
NAMES = M.NAMES; PARAM = sys.argv[1] if len(sys.argv) > 1 else 'sus_r2'; GI = int(sys.argv[2]) if len(sys.argv) > 2 else 0; J = NAMES.index(PARAM); TAKE = float(os.environ['FIXTAKE'])
LO, HI = M.LO, M.HI; FREE = [k for k in range(len(NAMES)) if k not in (J, len(NAMES) - 1)]
GRID = np.linspace(LO[J], HI[J], 7); VAL = float(GRID[GI])


def full(z):
    x = np.zeros(len(NAMES)); x[FREE] = z; x[J] = VAL; x[-1] = TAKE; return x


def neg(z):
    v = M.logp(full(z), 'flat'); return 1e6 if not np.isfinite(v) else -v


if __name__ == '__main__':
    mp0 = json.load(open(HERE / 'outputs/map_start.json')); x0 = np.array(mp0['x']); span = (HI - LO)[FREE]; rng = np.random.default_rng(1840 + 10 * J + GI)
    npop = int(os.environ.get('POP', 15)) * len(FREE); init = np.clip(x0[FREE] + 0.05 * span * rng.standard_normal((npop, len(FREE))), LO[FREE] + 1e-6 * span, HI[FREE] - 1e-6 * span); init[0] = np.clip(x0[FREE], LO[FREE], HI[FREE])
    t0 = time.time(); r = differential_evolution(neg, list(zip(LO[FREE], HI[FREE])), init=init, maxiter=int(os.environ.get('MAXITER', 40)), tol=1e-8, seed=1840 + GI, workers=int(os.environ.get('WORKERS', 12)), updating='deferred', polish=False)
    x = full(r.x); res = M.B.composite_logL(x)
    rec = dict(param=PARAM, grid_index=GI, value=VAL, logp=float(-r.fun), joint_logL=float(res[0]), nh_logL=float(res[1]), ve_y1=float(res[2]), ve_y2=float(res[3]), x=[float(v) for v in x], names=NAMES, nit=int(r.nit), nfev=int(r.nfev), wall_s=time.time() - t0)
    with open(HERE / 'outputs/profile_fits.jsonl', 'a') as f: f.write(json.dumps(rec) + '\n')
    print(PARAM, GI, VAL, 'logp', rec['logp'], 've', rec['ve_y1'], rec['ve_y2'], f"{rec['wall_s']:.0f}s", flush=True)
