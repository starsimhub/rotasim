"""Exp 118: diagnosis of the dip in the order-2 profile at symp_r2 = 0.25. Fine grid between 0 and 0.5 with LOCAL continuation: the whole initial
population is a jittered copy of one branch solution (A = exp116 best at r2=0, B = exp116 best at r2=0.5, C = exp116 best at r2=0.25), so each fit stays in
its branch basin. shape mode only. Usage: run_one_profile.py <r2> <branch A|B|C> <seed>.
Based on exp116: exp110 profile REPEATED with the base_beta upper bound widened from 1.5 to 6.0 (exp114 showed infnum+age and age_binned pushed against it).
Original exp110 docstring: converged profile of the order-2 symptom multiplier (symp_r2) of the exp101 infnum+age model (m = 0.43).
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
B.BASE_BOUNDS[0] = (np.log(0.05), np.log(6.0))   # widened from log(1.5); everything else as exp110
MODEL, M = 'infage', 0.43
NAMES, BOUNDS = B.names_bounds(MODEL); IDX = NAMES.index('symp_r2'); LO = np.array([b[0] for b in BOUNDS]); HI = np.array([b[1] for b in BOUNDS])
POPSIZE, MAXITER = 25, 150
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)


class _NegFixed:
    def __init__(self, mode, r2): self.mode, self.r2 = mode, r2
    def __call__(self, x):
        x = np.array(x, float); x[IDX] = self.r2
        return -B.composite_logL(x, self.mode, MODEL, M)[0]


SRC = {'A': 0.0, 'B': 0.5, 'C': 0.25}


def branch_start(branch):
    rows = [json.loads(l) for l in open(EXPS / '116_malawi_order2_profile_wide_beta/outputs/profile_shape.jsonl')]
    q = max((q for q in rows if q['symp_r2'] == SRC[branch]), key=lambda q: q['joint_logL'])
    return np.array([q['best_params'][n] for n in NAMES], float)


if __name__ == '__main__':
    r2, branch, seed = float(sys.argv[1]), sys.argv[2], int(sys.argv[3]); mode = 'shape'
    smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40))
    popsize = 2 if smoke else POPSIZE
    print(f'=== exp118 dip r2={r2} branch={branch} seed={seed} popsize={popsize} workers={workers}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); n = len(NAMES); npop = max(popsize * n, 5)
    w = np.clip(branch_start(branch), LO, HI); rng = np.random.default_rng(seed)
    init = np.clip(w + rng.normal(0.0, 0.03, (npop, n)) * (HI - LO), LO, HI); init[0] = w
    init[:, IDX] = r2
    res = differential_evolution(_NegFixed(mode, r2), BOUNDS, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init,
                                 workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = np.array(res.x, float); x[IDX] = r2
    joint, nh, ve, p_U = B.composite_logL(x, mode, MODEL, M)
    p, (p_age, order_mult) = B.params_from_vec(x, MODEL)
    print(f'r2={r2} branch {branch} seed {seed}: joint={joint:.2f} sus1={x[NAMES.index("sus_after_1")]:.2f} base_beta={np.exp(x[0]):.3f} mat={p.mat_mean_duration:.0f}d '
          f'p_age={p_age["<6m"]:.2f}/{p_age["6-11m"]:.2f}/{p_age["12plus"]:.2f} nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / 'dip_fits.jsonl').open('a') as f:
        f.write(json.dumps(dict(mode=mode, symp_r2=r2, branch=branch, seed=seed, joint_logL=joint, nh_logL=nh, mat_mean_d=p.mat_mean_duration,
                                best_params=dict(zip(NAMES, x)), p_symp_age=p_age, order_mult=order_mult, nit=int(res.nit), nfev=int(res.nfev),
                                wall_s=time.time() - t0)) + '\n')
