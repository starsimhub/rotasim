"""Exp 175 copy of exp174/fit_*.py: BETA_HI 100 (env), warm start from the exp174 fit of the same variant instead of exp172. Exp 174 doc: Exp 174 copy of exp172/fit_bangladesh.py: BETA_HI raised to 30 (env), exp172 fit of the same variant added to the start population. Exp 172 doc: Exp 172 copy of exp141/run_one_fit.py for bangladesh (infnum, take fixed 0.6, env VARIANT SIGMA_DIV BETA_HI). Exp 141 doc: Hasso Bangladesh case-age curve (nine bins, pooled hospital datasets) fitted with the exp102 PROVIDE two-window VE anchor (Y1 18 wk-12 m 0.507 +/- 0.0788, Y2 12-24 m 0.244 +/- 0.1574;
2 doses at 70/119 d, maternal-track mechanism, m = 0.43) and the course take FIXED at T_FIXED (default 0.7). Four structures, popsize 25, 150 generations, tol 1e-8.
Init: Latin hypercube plus the two exp124 Bangladesh fits of the same structure (their maternal durations often make take 0.7 infeasible, so those starts may score -1e6). Usage: run_one_fit.py <model> <seed>.  Env: WORKERS (default 40), SMOKE=1, OUT_OVERRIDE, T_FIXED."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np, signal
from scipy.optimize import differential_evolution
from scipy.stats import qmc
HERE = pathlib.Path(__file__).resolve().parent; E124 = HERE.parent / '124_hasso_hospital_age_by_site'
os.environ['HASSO_COUNTRY'] = 'bangladesh'; sys.path.insert(0, str(HERE))
_s = importlib.util.spec_from_file_location('exp172_bangladesh', HERE / 'seed_uk_bangladesh.py'); B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)
M = 0.43; POPSIZE, MAXITER = 25, 150
T_FIXED = float(os.environ.get('T_FIXED', 0.6))
OUT_DIR = pathlib.Path(os.environ.get('OUT_OVERRIDE', HERE / 'outputs')); OUT_DIR.mkdir(exist_ok=True, parents=True)


def evaluate(x, variant, model):  # variant unused (single anchor); kept for the output layout
    """-> (joint, nh, ve1, ve2, T, p_U, t_ll, ve1_ll, ve2_ll); joint = nh + take prior + VE term(s)."""
    bad = (-1e6, -1e6, float('nan'), float('nan'), float('nan'), float('nan'), 0.0, 0.0, 0.0)
    x = np.asarray(x, float); T = T_FIXED; xb = x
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
        ve1 = ve(B.Y1_LO_M, B.Y1_HI_M); ve2 = ve(B.Y2_LO_M, B.Y2_HI_M); t_ll = 0.0
        l1 = -0.5 * ((ve1 - B.VE_TARGET_Y1) / B.VE_SIGMA_Y1) ** 2; l2 = -0.5 * ((ve2 - B.VE_TARGET_Y2) / B.VE_SIGMA_Y2) ** 2
        if not (np.isfinite(ve1) and np.isfinite(ve2)): return bad
        return nh + t_ll + l1 + l2, nh, ve1, ve2, T, p_U, t_ll, l1, l2
    except Exception:
        return bad
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0); signal.signal(signal.SIGALRM, old)


class _Neg:
    def __init__(self, variant, model): self.variant, self.model = variant, model
    def __call__(self, x): return -evaluate(x, self.variant, self.model)[0]


def warm_starts(model, names, k=2):
    p = E124 / 'outputs' / f'fits_bangladesh_{model}_shape.jsonl'
    rows = sorted((json.loads(l) for l in open(p)), key=lambda r: -r['joint_logL'])
    out = [np.array([r['best_params'][n] for n in names]) for r in rows[:k]]
    out += [np.array([json.loads(l)['best_params'][n] for n in names]) for l in open(HERE.parent / '141_bangladesh_hasso_provide_anchor/outputs/fits_bangladesh_infnum_provide.jsonl')]
    out += [np.array([json.loads(l)['best_params'][n] for n in names], float) for l in open(HERE.parent / f"174_hasso_infnum_beta_cap30/outputs/fits_bangladesh_infnum_{os.environ['VARIANT']}.jsonl")]
    return out


if __name__ == '__main__':
    model, seed = sys.argv[1], int(sys.argv[2]); variant = 'provide'; assert model in B.SYMP_NAMES
    names, bounds = B.names_bounds(model); bounds = list(bounds); LO = np.array([b[0] for b in bounds]); HI = np.array([b[1] for b in bounds])
    smoke = bool(os.environ.get('SMOKE')); workers = int(os.environ.get('WORKERS', 40)); popsize = 2 if smoke else POPSIZE
    print(f'=== exp141 model={model} variant={variant} seed={seed} popsize={popsize} workers={workers}{" SMOKE" if smoke else ""} ===', flush=True)
    t0 = time.time(); n = len(bounds); npop = max(popsize * n, 5)
    init = qmc.scale(qmc.LatinHypercube(d=n, seed=seed).random(npop), LO, HI)
    for i, w in enumerate(warm_starts(model, names)[:npop]): init[i] = np.clip(w, LO, HI)
    res = differential_evolution(_Neg(variant, model), bounds, maxiter=1 if smoke else MAXITER, popsize=popsize, tol=1e-8, seed=seed, init=init,
                                 workers=2 if smoke else workers, updating='deferred', polish=not smoke)
    x = np.array(res.x, float); joint, nh, ve1, ve2, T, p_U, t_ll, l1, l2 = evaluate(x, variant, model); p, (p_age, order_mult) = B.params_from_vec(x, model)
    print(f'{model} {variant} seed {seed}: joint={joint:.2f} nh={nh:.2f} VE1={ve1:.3f} VE2={ve2:.3f} T={T:.3f} p_U={p_U:.3f} mat={p.mat_mean_duration:.0f}d nit={res.nit} [{time.time() - t0:.0f}s]', flush=True)
    with (OUT_DIR / f'fits_bangladesh_{model}_{B.VARIANT}.jsonl').open('a') as f:
        f.write(json.dumps(dict(model=model, variant=B.VARIANT, sigma_div=B.SIGMA_DIV, beta_hi=B.BETA_HI, seed=seed, m=M, joint_logL=joint, nh_logL=nh, ve1=ve1, ve2=ve2, course_take=T, p_U=p_U, take_ll=t_ll, ve1_ll=l1, ve2_ll=l2,
                                mat_mean_d=p.mat_mean_duration, best_params=dict(zip(names, x)), p_symp_age=p_age, order_mult=order_mult,
                                n_params=n, nit=int(res.nit), nfev=int(res.nfev), wall_s=time.time() - t0)) + '\n')
