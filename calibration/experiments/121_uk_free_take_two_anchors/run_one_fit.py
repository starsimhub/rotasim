"""Exp 121: UK ODE fit with the course take FREE (prior N(0.9, 0.05), bounds 0.5-0.99) instead of pinned at 0.9, m = 0.43.
Variants: v1 = shape + <12 m VE anchor (0.85 +/- 0.0434, as exp120); v2 = v1 + a second anchor on VE in 12-24 m (0.54, 95% CI 15-75 -> sigma 0.153;
the paper reports 'from 12 months'; the 24 m upper edge is my assumption).  Everything else as exp120 (objective, bounds, popsize 25, 150 generations, tol 1e-8).
Warm starts: exp120 ve-mode best fits of the same model (+ take 0.9) and Latin hypercube only - NOT this experiment's own earlier seeds.
Usage: run_one_fit.py <model> <variant v1|v2> <seed>.  Env: WORKERS (default 40), SMOKE=1, OUT_OVERRIDE."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np, signal
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; E120 = HERE.parent / '120_uk_ode_shape_ve'
sys.path.insert(0, str(E120))
_s = importlib.util.spec_from_file_location('exp120_uk', E120 / 'run_one_seed_uk.py'); B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)
M = 0.43; POPSIZE, MAXITER = 25, 150
T_PRIOR_MU, T_PRIOR_SD, T_BOUNDS = 0.9, 0.05, (0.5, 0.99)
VE2_LO_M, VE2_HI_M, VE2_TARGET, VE2_SIGMA = 12.0, 24.0, 0.54, 0.153
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)


def evaluate(x, variant, model):
    """-> (joint, nh, ve1, ve2, T, p_U, t_ll, ve1_ll, ve2_ll); joint = nh + take prior + VE term(s)."""
    bad = (-1e6, -1e6, float('nan'), float('nan'), float('nan'), float('nan'), 0.0, 0.0, 0.0)
    x = np.asarray(x, float); T = float(x[-1]); xb = x[:-1]
    old = signal.signal(signal.SIGALRM, B._alarm_handler); signal.setitimer(signal.ITIMER_REAL, B.EVAL_TIMEOUT_S)
    try:
        p, (p_age, order_mult) = B.params_from_vec(xb, model)
        Y = B.simulate_age(p, n_agents=40_000, years=60, n_eval=400).y[:, -1].reshape(B.N_AGE_BINS, B.N_STATE)
        foi = B.N_CONTACTS * p.base_beta * (Y[:, B.IDX_IS].sum() + 0.1 * Y[:, B.IDX_IA].sum()) / Y.sum()
        cp = B.CohortParams(foi_eq=foi, sigma=p.sigma, mat_mean_duration_days=p.mat_mean_duration, p_symp_age=p_age, order_mult=order_mult)
        au, cu = B.cum_symp_curve(B.simulate_cohort(cp, max_age_months=B.MAX_AGE_MONTHS, n_eval=1200))
        mass = np.clip(np.interp(B.BIN_HI, au, cu) - np.interp(B.BIN_LO, au, cu), 1e-12, None)
        nh = float(np.sum(B.BIN_POS * np.log(mass / mass.sum())))
        p_U, feasible, _ = B.solve_p_U(T, M, p.mat_mean_duration, B.DOSE_AGES_DAYS)
        if not feasible: return bad
        av, cv = B.cum_symp_curve(B.simulate_cohort(cp, max_age_months=B.MAX_AGE_MONTHS, n_eval=1200, dose_ages_days=B.DOSE_AGES_DAYS, coverage=1.0, take=p_U, take_M=M * p_U))
        ve = lambda lo, hi: 1 - (np.interp(hi, av, cv) - np.interp(lo, av, cv)) / (np.interp(hi, au, cu) - np.interp(lo, au, cu))
        ve1 = ve(B.VE_LO_M, B.VE_HI_M); ve2 = ve(VE2_LO_M, VE2_HI_M)
        t_ll = -0.5 * ((T - T_PRIOR_MU) / T_PRIOR_SD) ** 2; l1 = -0.5 * ((ve1 - B.VE_TARGET) / B.VE_SIGMA) ** 2
        l2 = -0.5 * ((ve2 - VE2_TARGET) / VE2_SIGMA) ** 2 if variant == 'v2' else 0.0
        if not (np.isfinite(ve1) and np.isfinite(ve2)): return bad
        return nh + t_ll + l1 + l2, nh, ve1, ve2, T, p_U, t_ll, l1, l2
    except Exception:
        return bad
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0); signal.signal(signal.SIGALRM, old)


class _Neg:
    def __init__(self, variant, model): self.variant, self.model = variant, model
    def __call__(self, x): return -evaluate(x, self.variant, self.model)[0]


def warm_starts(model, names, k=3):
    p = E120 / 'outputs' / f'fits_{model}_ve.jsonl'
    rows = sorted((json.loads(l) for l in open(p)), key=lambda r: -r['joint_logL']) if p.exists() else []
    return [np.append([r['best_params'][n] for n in names], 0.9) for r in rows[:k]]


if __name__ == '__main__':
    model, variant, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); assert model in B.SYMP_NAMES and variant in ('v1', 'v2')
    names, bounds = B.names_bounds(model); bounds = bounds + [T_BOUNDS]; LO = np.array([b[0] for b in bounds]); HI = np.array([b[1] for b in bounds])
    smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40)); popsize = 2 if smoke else POPSIZE
    print(f'=== exp121 model={model} variant={variant} seed={seed} popsize={popsize} workers={workers}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); n = len(bounds); npop = max(popsize * n, 5)
    init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    for i, w in enumerate(warm_starts(model, names)[:npop]): init[i] = np.clip(w, LO, HI)
    res = differential_evolution(_Neg(variant, model), bounds, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init,
                                 workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = np.array(res.x, float); joint, nh, ve1, ve2, T, p_U, t_ll, l1, l2 = evaluate(x, variant, model); p, (p_age, order_mult) = B.params_from_vec(x[:-1], model)
    print(f'{model} {variant} seed {seed}: joint={joint:.2f} nh={nh:.2f} ve1={ve1:.3f} ve2={ve2:.3f} T={T:.3f} p_U={p_U:.3f} mat={p.mat_mean_duration:.0f}d nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'fits_{model}_{variant}.jsonl').open('a') as f:
        f.write(json.dumps(dict(model=model, variant=variant, seed=seed, m=M, joint_logL=joint, nh_logL=nh, ve1=ve1, ve2=ve2, course_take=T, p_U=p_U, take_ll=t_ll, ve1_ll=l1, ve2_ll=l2,
                                mat_mean_d=p.mat_mean_duration, best_params=dict(zip(names + ['course_take'], x)), p_symp_age=p_age, order_mult=order_mult,
                                n_params=n, nit=int(res.nit), nfev=int(res.nfev), wall_s=time.time() - t0)) + '\n')
