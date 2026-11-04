"""Exp 119: converged refit of the exp102 Bangladesh fits (maternal-track mechanism, m = 0.43, PROVIDE two-dose schedule 70/119 d, two-window VE anchor).
Exp102 used popsize 15 and 60 generations and every fit stopped at the generation cap (nit = 60), as the Malawi infnum+age fits did before exp110.
Here: popsize 25, up to 150 generations, tol 1e-8, and an initial population of Latin hypercube + the best exp102 solutions.
Usage: run_one_fit.py <model age_binned|infnum> <variant pin|free> <seed>.  pin = course take fixed 0.6 (exp102 main); free = course take a fitted parameter,
prior N(0.5, 0.25), floor 0.353 (exp102 sensitivity).  Env: WORKERS (default 40), SMOKE=1, OUT_OVERRIDE."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; E102 = HERE.parent / '102_india_bangladesh_maternal_vaccine_interaction'
POPSIZE, MAXITER = 25, 150
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)
model, variant, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
assert model in ('age_binned', 'infnum') and variant in ('pin', 'free')
_f = E102 / (f'run_one_seed_bd_{model}_freetake.py' if variant == 'free' else f'run_one_seed_bd_{model}.py')
_s = importlib.util.spec_from_file_location('exp102_worker', _f); W = importlib.util.module_from_spec(_s); _s.loader.exec_module(W)
BOUNDS = list(W.BOUNDS) + ([(W.T_FLOOR, 0.99)] if variant == 'free' else [])
LO = np.array([b[0] for b in BOUNDS]); HI = np.array([b[1] for b in BOUNDS]); NAMES = list(W.PARAM_NAMES)


class _Neg:
    def __call__(self, x): return -W.composite_logL(np.asarray(x, float))[0]


def vec(r):
    x = [r['best_params'][n] for n in NAMES]
    if variant == 'free': x.append(r.get('course_take') if r.get('course_take') is not None else 0.6)
    return np.array(x, float)


def warm_starts(k=8):
    rd = lambda p: [json.loads(l) for l in open(p)] if p.exists() else []
    own = rd(E102 / 'outputs' / (f'seed_runs_bd_{model}_freetake.jsonl' if variant == 'free' else f'seed_runs_bd_{model}_m043.jsonl'))
    other = rd(E102 / 'outputs' / (f'seed_runs_bd_{model}_m043.jsonl' if variant == 'free' else f'seed_runs_bd_{model}_freetake.jsonl'))
    own.sort(key=lambda r: -r['joint_logL']); other.sort(key=lambda r: -r['joint_logL'])
    rows = own[:6] + other[:2]
    out = []
    for r in rows[:k]:
        x = vec(r) if (variant == 'pin' or 'course_take' in r) else np.append([r['best_params'][n] for n in NAMES], 0.6)
        if variant == 'pin' and len(x) != len(NAMES): x = x[:len(NAMES)]
        out.append(x)
    return out


if __name__ == '__main__':
    smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40)); popsize = 2 if smoke else POPSIZE
    print(f'=== exp119 model={model} variant={variant} seed={seed} popsize={popsize} workers={workers}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); n = len(BOUNDS); npop = max(popsize * n, 5)
    init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    for i, w in enumerate(warm_starts()[:npop]): init[i] = np.clip(w, LO, HI)
    res = differential_evolution(_Neg(), BOUNDS, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init,
                                 workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    joint, nh, y1, y2 = W.composite_logL(np.asarray(res.x, float))
    T = float(res.x[-1]) if variant == 'free' else 0.6
    print(f'{model} {variant} seed {seed}: joint={joint:.2f} nh={nh:.2f} ve_y1={y1:.3f} ve_y2={y2:.3f} take={T:.3f} nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'fits_{model}_{variant}.jsonl').open('a') as f:
        f.write(json.dumps(dict(model=model, variant=variant, seed=seed, joint_logL=joint, nh_logL=nh, ve_y1=y1, ve_y2=y2, course_take=T,
                                best_params=dict(zip(NAMES, [float(v) for v in res.x[:len(NAMES)]])), nit=int(res.nit), nfev=int(res.nfev), wall_s=time.time() - t0)) + '\n')
