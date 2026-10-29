"""Exp 108: profile likelihood over the order-2 symptom multiplier (symp_r2) of the exp101 infnum+age model (m = 0.43).
Fix symp_r2 at a grid value, refit the other 13 parameters by differential evolution (exp101 settings), report joint/shape logL and VE.
Usage: run_one_profile.py <mode shape|ve> <symp_r2> <seed>.  Env: WORKERS (default 40), SMOKE=1, OUT_OVERRIDE.
Order-2 multiplier = symp_r2, order-3+ multiplier = symp_r2 * symp_r3 (exp101 `symp_from`)."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
from scipy.optimize import differential_evolution
HERE = pathlib.Path(__file__).resolve().parent; E101 = HERE.parent / '101_malawi_maternal_vaccine_interaction'
sys.path.insert(0, str(E101))
_s = importlib.util.spec_from_file_location('exp101_run_one_seed', E101 / 'run_one_seed.py'); B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)
MODEL, M = 'infage', 0.43
NAMES, BOUNDS = B.names_bounds(MODEL); IDX = NAMES.index('symp_r2')
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)


class _NegFixed:
    """Picklable objective with symp_r2 clamped to the profile value."""
    def __init__(self, mode, r2): self.mode, self.r2 = mode, r2
    def __call__(self, x):
        x = np.array(x, float); x[IDX] = self.r2
        return -B.composite_logL(x, self.mode, MODEL, M)[0]


if __name__ == '__main__':
    mode, r2, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40))
    print(f'=== exp108 profile mode={mode} symp_r2={r2} seed={seed} workers={workers}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time()
    res = differential_evolution(_NegFixed(mode, r2), BOUNDS, maxiter=1 if smoke else 60, popsize=2 if smoke else 15, tol=1e-6, seed=seed,
                                 workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = np.array(res.x, float); x[IDX] = r2
    joint, nh, ve, p_U = B.composite_logL(x, mode, MODEL, M)
    p, (p_age, order_mult) = B.params_from_vec(x, MODEL)
    print(f'symp_r2={r2} seed {seed}: joint={joint:.2f} nh={nh:.2f} ve={ve:.4f} p_U={p_U:.3f} mat={p.mat_mean_duration:.0f}d '
          f'p_age={p_age["<6m"]:.2f}/{p_age["6-11m"]:.2f}/{p_age["12plus"]:.2f} mult={order_mult[1]:.2f}/{order_mult[2]:.2f} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'profile_{mode}.jsonl').open('a') as f:
        f.write(json.dumps(dict(mode=mode, symp_r2=r2, seed=seed, joint_logL=joint, nh_logL=nh, ve=ve, p_U=p_U, mat_mean_d=p.mat_mean_duration,
                                best_params=dict(zip(NAMES, x)), p_symp_age=p_age, order_mult=order_mult, nit=int(res.nit), nfev=int(res.nfev),
                                wall_s=time.time() - t0)) + '\n')
