"""Exp 110: converged profile of the order-2 symptom multiplier (symp_r2) of the exp101 infnum+age model (m = 0.43).
Same objective as exp108 but a harder search: popsize 25, up to 150 generations, and a WARM-STARTED initial population
(Latin hypercube + the best known solutions from exp101/exp108, with symp_r2 overwritten by the fixed value).
Usage: run_one_profile.py <mode shape|ve> <symp_r2> <seed>.  Env: WORKERS (default 40), SMOKE=1, OUT_OVERRIDE."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; E101 = EXPS / '101_malawi_maternal_vaccine_interaction'
sys.path.insert(0, str(E101))
_s = importlib.util.spec_from_file_location('exp101_run_one_seed', E101 / 'run_one_seed.py'); B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)
MODEL, M = 'infage', 0.43
NAMES, BOUNDS = B.names_bounds(MODEL); IDX = NAMES.index('symp_r2'); LO = np.array([b[0] for b in BOUNDS]); HI = np.array([b[1] for b in BOUNDS])
POPSIZE, MAXITER = 25, 150
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)


class _NegFixed:
    def __init__(self, mode, r2): self.mode, self.r2 = mode, r2
    def __call__(self, x):
        x = np.array(x, float); x[IDX] = self.r2
        return -B.composite_logL(x, self.mode, MODEL, M)[0]


def warm_starts(mode, k=8):
    """Best known solutions for this mode: exp101 free fits (m=0.43) and exp108 profile fits, ranked by logL (any symp_r2)."""
    rows = [json.loads(l) for l in open(E101 / f'outputs/seed_runs_infage_{mode}_m043.jsonl')]
    p108 = EXPS / f'108_malawi_order2_symptom_profile/outputs/profile_{mode}.jsonl'
    if p108.exists(): rows += [json.loads(l) for l in open(p108)]
    rows.sort(key=lambda r: -r['joint_logL'])
    return [np.array([r['best_params'][n] for n in NAMES], float) for r in rows[:k]]


if __name__ == '__main__':
    mode, r2, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40))
    popsize = 2 if smoke else POPSIZE
    print(f'=== exp110 profile mode={mode} symp_r2={r2} seed={seed} popsize={popsize} workers={workers}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); n = len(NAMES); npop = max(popsize * n, 5)
    init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    ws = warm_starts(mode)
    for i, w in enumerate(ws[:npop]): init[i] = np.clip(w, LO, HI)
    init[:, IDX] = r2
    res = differential_evolution(_NegFixed(mode, r2), BOUNDS, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init,
                                 workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = np.array(res.x, float); x[IDX] = r2
    joint, nh, ve, p_U = B.composite_logL(x, mode, MODEL, M)
    p, (p_age, order_mult) = B.params_from_vec(x, MODEL)
    print(f'symp_r2={r2} seed {seed}: joint={joint:.2f} nh={nh:.2f} ve={ve:.4f} p_U={p_U:.3f} mat={p.mat_mean_duration:.0f}d '
          f'p_age={p_age["<6m"]:.2f}/{p_age["6-11m"]:.2f}/{p_age["12plus"]:.2f} mult={order_mult[1]:.2f}/{order_mult[2]:.2f} nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'profile_{mode}.jsonl').open('a') as f:
        f.write(json.dumps(dict(mode=mode, symp_r2=r2, seed=seed, joint_logL=joint, nh_logL=nh, ve=ve, p_U=p_U, mat_mean_d=p.mat_mean_duration,
                                best_params=dict(zip(NAMES, x)), p_symp_age=p_age, order_mult=order_mult, nit=int(res.nit), nfev=int(res.nfev),
                                wall_s=time.time() - t0)) + '\n')
