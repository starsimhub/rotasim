"""Exp 112: converged free fit of one Malawi symptom structure (infage = infnum+age, mono, agebinned, infnum) at m = 0.43.
Same objective/bounds as exp101 (run_one_seed.py) with the exp110 search effort: popsize 25, up to 150 generations, tol 1e-8, and a WARM-STARTED initial population
(Latin hypercube + the best known solutions for this model and mode from exp101; for infage also the exp110 profile fits, whose fixed symp_r2 is simply a starting point here).
Usage: run_one_fit.py <model> <mode shape|ve> <seed>.  Env: WORKERS (default 40), SMOKE=1, OUT_OVERRIDE."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; E101 = EXPS / '101_malawi_maternal_vaccine_interaction'
sys.path.insert(0, str(E101))
_s = importlib.util.spec_from_file_location('exp101_run_one_seed', E101 / 'run_one_seed.py'); B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)
M = 0.43; POPSIZE, MAXITER = 25, 150
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)


class _Neg:
    def __init__(self, mode, model): self.mode, self.model = mode, model
    def __call__(self, x): return -B.composite_logL(np.array(x, float), self.mode, self.model, M)[0]


def warm_starts(model, mode, names, k=8):
    rows = []
    f = E101 / f'outputs/seed_runs_{model}_{mode}_m043.jsonl'
    if f.exists(): rows += [json.loads(l) for l in open(f)]
    p110 = EXPS / f'110_malawi_order2_profile_converged/outputs/profile_{mode}.jsonl'
    if model == 'infage' and p110.exists(): rows += [json.loads(l) for l in open(p110)]
    rows.sort(key=lambda r: -r['joint_logL'])
    return [np.array([r['best_params'][n] for n in names], float) for r in rows[:k]]


if __name__ == '__main__':
    model, mode, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); assert model in B.SYMP_NAMES and mode in ('shape', 've')
    names, bounds = B.names_bounds(model); LO = np.array([b[0] for b in bounds]); HI = np.array([b[1] for b in bounds])
    smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40)); popsize = 2 if smoke else POPSIZE
    print(f'=== exp112 model={model} mode={mode} seed={seed} popsize={popsize} workers={workers}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); n = len(names); npop = max(popsize * n, 5)
    init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    for i, w in enumerate(warm_starts(model, mode, names)[:npop]): init[i] = np.clip(w, LO, HI)
    res = differential_evolution(_Neg(mode, model), bounds, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init,
                                 workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = np.array(res.x, float); joint, nh, ve, p_U = B.composite_logL(x, mode, model, M); p, (p_age, order_mult) = B.params_from_vec(x, model)
    print(f'{model} {mode} seed {seed}: joint={joint:.2f} nh={nh:.2f} ve={ve:.4f} p_U={p_U:.3f} mat={p.mat_mean_duration:.0f}d '
          f'mult={order_mult[1]:.2f}/{order_mult[2]:.2f} nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'fits_{model}_{mode}.jsonl').open('a') as f:
        f.write(json.dumps(dict(model=model, mode=mode, seed=seed, m=M, joint_logL=joint, nh_logL=nh, ve=ve, p_U=p_U, mat_mean_d=p.mat_mean_duration,
                                best_params=dict(zip(names, x)), p_symp_age=p_age, order_mult=order_mult, n_params=n, nit=int(res.nit), nfev=int(res.nfev),
                                wall_s=time.time() - t0)) + '\n')
