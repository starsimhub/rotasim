"""Exp 188: Malawi profile fits. Usage: profile_fit.py <param> <grid_index 0-6>, param in {sus_after_1, sus_r2, sus_r3, p_symp_order2}. Fixes the parameter at its 7-point grid value (bounds of the exp174 Malawi 'wide' infnum fit, base_beta cap 30), course take at the 0.6 pin, and refits the other 11 parameters by differential evolution warm-started at the exp174 Malawi wide fit; objective = exp172/174 `composite_logL` (hospital case-age shape, ITS and Madhi VE anchors; about 14 s per evaluation). Env: WORKERS, MAXITER (30), POP (8). Appends to outputs/profile_fits.jsonl."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
os.environ.update(HASSO_COUNTRY='malawi', VARIANT='wide', BETA_HI='30.0', T_FIXED='0.6', SIGMA_DIV='1.0')
import numpy as np
from scipy.optimize import differential_evolution
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; E174 = EXPS / '174_hasso_infnum_beta_cap30'; sys.path.insert(0, str(E174))
_s = importlib.util.spec_from_file_location('exp174_seed_uk_malawi', E174 / 'seed_uk_malawi.py'); B = importlib.util.module_from_spec(_s); sys.modules['exp174_seed_uk_malawi'] = B; _s.loader.exec_module(B)
MODEL, MODE, MM = 'infnum', 'madhi3_its', 0.43
NAMES, BOUNDS = B.names_bounds(MODEL); LO = np.array([b[0] for b in BOUNDS], float); HI = np.array([b[1] for b in BOUNDS], float)
PARAM = sys.argv[1] if len(sys.argv) > 1 else 'sus_r2'; GI = int(sys.argv[2]) if len(sys.argv) > 2 else 0; J = NAMES.index(PARAM); FREE = [k for k in range(len(NAMES)) if k != J]; VAL = float(np.linspace(LO[J], HI[J], 7)[GI])


def full(z): x = np.zeros(len(NAMES)); x[FREE] = z; x[J] = VAL; return x


def neg(z):
    try: v = B.composite_logL(full(z), MODE, MODEL, MM)[0]
    except Exception: return 1e6
    return 1e6 if not np.isfinite(v) else -float(v)


if __name__ == '__main__':
    r0 = json.loads(open(E174 / 'outputs/fits_malawi_infnum_wide.jsonl').readline()); x0 = np.array([r0['best_params'][n] for n in NAMES], float); span = (HI - LO)[FREE]; rng = np.random.default_rng(1880 + 10 * J + GI)
    npop = int(os.environ.get('POP', 8)) * len(FREE); init = np.clip(x0[FREE] + 0.05 * span * rng.standard_normal((npop, len(FREE))), LO[FREE] + 1e-6 * span, HI[FREE] - 1e-6 * span); init[0] = np.clip(x0[FREE], LO[FREE], HI[FREE])
    t0 = time.time(); r = differential_evolution(neg, list(zip(LO[FREE], HI[FREE])), init=init, maxiter=int(os.environ.get('MAXITER', 30)), tol=1e-8, seed=1880 + GI, workers=int(os.environ.get('WORKERS', 12)), updating='deferred', polish=False)
    x = full(r.x); joint, nh, ve, p_U = B.composite_logL(x, MODE, MODEL, MM); p, (p_age, order_mult) = B.params_from_vec(x, MODEL); ve_its = float(B.its_pop_ve(p, p_age, order_mult))
    rec = dict(param=PARAM, grid_index=GI, value=VAL, logp=float(joint), nh_logL=float(nh), ve_madhi=float(ve), ve_its=ve_its, p_U=float(p_U), mat_mean_d=float(p.mat_mean_duration), p_symp_age=p_age, order_mult=[float(v) for v in order_mult], x=[float(v) for v in x], names=NAMES, nit=int(r.nit), nfev=int(r.nfev), wall_s=time.time() - t0)
    with open(HERE / 'outputs/profile_fits.jsonl', 'a') as f: f.write(json.dumps(rec) + '\n')
    print(PARAM, GI, round(VAL, 3), 'joint', round(float(joint), 2), 'nh', round(float(nh), 2), 've_madhi', round(float(ve), 3), 've_its', round(ve_its, 3), f"{rec['wall_s']:.0f}s", flush=True)
