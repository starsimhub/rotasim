"""Exp 144: profile of the order-3 susceptibility ratio sus_r3 (susceptibility to the 4th and later infection = sus_after_1 * sus_r2 * sus_r3) for the Malawi infnum+age model
(exp101 'infage', m = 0.43, base_beta bound widened to 6.0 as exp116). Exp116/114 fits put sus_r3 at 0.000 (its lower bound) in every seed. Here sus_r3 is FIXED at 0, 0.05, 0.1, 0.25, 0.5, 1.0
and everything else, including symp_r2, is refitted (VE-anchored 've' mode only; popsize 25, up to 150 generations, warm starts from exp116/114 fits with sus_r3 overwritten).
Usage: run_one_profile.py <mode ve|shape> <sus_r3> <seed>.  Env: WORKERS (default 40), SMOKE=1, OUT_OVERRIDE."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; E101 = EXPS / '101_malawi_maternal_vaccine_interaction'
sys.path.insert(0, str(E101))
_s = importlib.util.spec_from_file_location('exp101_run_one_seed', E101 / 'run_one_seed.py'); B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)
B.BASE_BOUNDS[0] = (np.log(0.05), np.log(6.0))   # widened from log(1.5) as exp116
MODEL, M = 'infage', 0.43
NAMES, BOUNDS = B.names_bounds(MODEL); IDX = NAMES.index('sus_r3'); LO = np.array([b[0] for b in BOUNDS]); HI = np.array([b[1] for b in BOUNDS])
POPSIZE, MAXITER = 25, 150
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)


class _NegFixed:
    def __init__(self, mode, r2): self.mode, self.r2 = mode, r2
    def __call__(self, x):
        x = np.array(x, float); x[IDX] = self.r2
        return -B.composite_logL(x, self.mode, MODEL, M)[0]


def warm_starts(mode, r2, k=9):
    """Best exp116 profile fits (symp_r2 = 1.0 and 0.75), then exp114 free infnum+age fits; sus_r3 is overwritten by the caller."""
    rd = lambda p: [json.loads(l) for l in open(p)]
    r116 = sorted(rd(EXPS / f'116_malawi_order2_profile_wide_beta/outputs/profile_{mode}.jsonl'), key=lambda r: -r['joint_logL'])
    e114 = sorted(rd(EXPS / f'114_malawi_model_comparison_wide_beta/outputs/fits_infage_{mode}.jsonl'), key=lambda r: -r['joint_logL'])
    rows = r116[:6] + e114[:3]
    return [np.array([r['best_params'][n] for n in NAMES], float) for r in rows[:k]]


if __name__ == '__main__':
    mode, r2, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40))
    popsize = 2 if smoke else POPSIZE
    print(f'=== exp144 profile mode={mode} sus_r3={r2} seed={seed} popsize={popsize} workers={workers}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); n = len(NAMES); npop = max(popsize * n, 5)
    init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    ws = warm_starts(mode, r2)
    for i, w in enumerate(ws[:npop]): init[i] = np.clip(w, LO, HI)
    init[:, IDX] = r2
    res = differential_evolution(_NegFixed(mode, r2), BOUNDS, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init,
                                 workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = np.array(res.x, float); x[IDX] = r2
    joint, nh, ve, p_U = B.composite_logL(x, mode, MODEL, M)
    p, (p_age, order_mult) = B.params_from_vec(x, MODEL)
    print(f'sus_r3={r2} seed {seed}: joint={joint:.2f} nh={nh:.2f} ve={ve:.4f} p_U={p_U:.3f} mat={p.mat_mean_duration:.0f}d '
          f'p_age={p_age["<6m"]:.2f}/{p_age["6-11m"]:.2f}/{p_age["12plus"]:.2f} mult={order_mult[1]:.2f}/{order_mult[2]:.2f} sus={x[1]:.2f}/{x[2]:.2f} beta={np.exp(x[0]):.2f} nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'profile_{mode}.jsonl').open('a') as f:
        f.write(json.dumps(dict(mode=mode, sus_r3=r2, seed=seed, joint_logL=joint, nh_logL=nh, ve=ve, p_U=p_U, mat_mean_d=p.mat_mean_duration,
                                best_params=dict(zip(NAMES, x)), p_symp_age=p_age, order_mult=order_mult, nit=int(res.nit), nfev=int(res.nfev),
                                wall_s=time.time() - t0)) + '\n')
