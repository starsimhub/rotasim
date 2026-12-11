"""Exp 174 copy of exp172/fit_malawi.py: BETA_HI raised to 30 (env), exp172 fit of the same variant added to the start population. Exp 172 doc: Exp 172 copy of exp165/run_one_fit.py (Malawi infnum, mode madhi3_its) with env VARIANT, SIGMA_DIV, BETA_HI. exp165 doc: (copy of exp127 driver): one structure fitted to the Hasso pooled Malawi curve plus the ITS population-VE anchor (mode its). Init: Latin hypercube plus the two exp124 fits of the same structure (not independent seeds). Usage: run_one_fit.py <model> its <seed>."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
sys.path.insert(0, str(HERE))
_s = importlib.util.spec_from_file_location('exp172_seed_uk_malawi', HERE / 'seed_uk_malawi.py'); B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)
M = 0.43; POPSIZE, MAXITER = 12, 80   # smaller than exp124 (25, 150): each evaluation runs 2 population simulations (~10 s)
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)


class _Neg:
    def __init__(self, mode, model): self.mode, self.model = mode, model
    def __call__(self, x): return -B.composite_logL(np.array(x, float), self.mode, self.model, M)[0]


def warm_starts(model, mode, names, k=8):
    """The exp124 Malawi fits of this structure (2 seeds), as start points."""
    out = []
    for l in open(EXPS / '124_hasso_hospital_age_by_site/outputs' / f'fits_malawi_{model}_shape.jsonl'):
        r = json.loads(l); out.append(np.array([r['best_params'][k_] for k_ in names], float))
    for l in open(EXPS / '165_malawi_madhi_3dose_refit/outputs/fits_malawi_infnum_madhi3_its.jsonl'):
        r = json.loads(l); out.append(np.array([r['best_params'][k_] for k_ in names], float))
    out += [np.array([json.loads(l)['best_params'][n] for n in names], float) for l in open(HERE.parent / f"172_hasso_infnum_anchor_refit/outputs/fits_malawi_infnum_{os.environ['VARIANT']}.jsonl")]
    return out


if __name__ == '__main__':
    model, mode, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); assert model == 'infnum' and mode == 'madhi3_its'
    names, bounds = B.names_bounds(model); LO = np.array([b[0] for b in bounds]); HI = np.array([b[1] for b in bounds])
    smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40)); popsize = 2 if smoke else POPSIZE
    print(f'=== exp165 model={model} mode={mode} seed={seed} popsize={popsize} workers={workers}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); n = len(names); npop = max(popsize * n, 5)
    init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    for i, w in enumerate(warm_starts(model, mode, names)[:npop]): init[i] = np.clip(w, LO, HI)
    res = differential_evolution(_Neg(mode, model), bounds, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init,
                                 workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = np.array(res.x, float); joint, nh, ve, p_U = B.composite_logL(x, mode, model, M); p, (p_age, order_mult) = B.params_from_vec(x, model)
    ve_its = float(B.its_pop_ve(p, p_age, order_mult))
    print(f'{model} {mode} seed {seed}: ITS popVE={ve_its:.3f} joint={joint:.2f} nh={nh:.2f} MadhiVE={ve:.4f} p_U={p_U:.3f} mat={p.mat_mean_duration:.0f}d '
          f'mult={order_mult[1]:.2f}/{order_mult[2]:.2f} nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'fits_{B.COUNTRY}_{model}_{B.VARIANT}.jsonl').open('a') as f:
        f.write(json.dumps(dict(model=model, mode=mode, variant=B.VARIANT, sigma_div=B.SIGMA_DIV, beta_hi=B.BETA_HI, seed=seed, m=M, joint_logL=joint, nh_logL=nh, ve_madhi=ve, ve_its=ve_its, p_U=p_U, mat_mean_d=p.mat_mean_duration,
                                best_params=dict(zip(names, x)), p_symp_age=p_age, order_mult=order_mult, n_params=n, nit=int(res.nit), nfev=int(res.nfev),
                                wall_s=time.time() - t0)) + '\n')
