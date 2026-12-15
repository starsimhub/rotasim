"""Exp 183 (copy of exp180 mcmc.py; take fixed at FIXTAKE, default 0.6): affine-invariant ensemble MCMC (Goodman-Weare stretch move, a = 2, parallel half-ensemble updates) on the exp148 India (Vellore/TN) cohort composite likelihood.
Usage: mcmc.py <flat|litprior> [steps]. Env: WORKERS, NENS (ensembles, default 4), NW (walkers per ensemble, default 28), SMOKE=1.
Four independent ensembles per prior setting; chains saved as outputs/chain_<prior>.npz (checkpointed every 25 steps, resumable): arrays chain[ens, step, walker, dim], logp[ens, step, walker]."""
import os, sys, json, time, pathlib, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
import multiprocessing as mp
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; SITE = os.environ.get('SITE', 'india')   # india (exp148 worker) or bangladesh (exp102 worker, exp147 fits)
E148 = EXPS / ('148_india_cohort_infnum_litprior' if SITE == 'india' else '102_india_bangladesh_maternal_vaccine_interaction'); FITS = EXPS / ('148_india_cohort_infnum_litprior/outputs/fits_india_cohort_infnum_litprior.jsonl' if SITE == 'india' else '147_infnum_literature_priors_cohort/outputs/fits_bangladesh_cohort_infnum_litprior.jsonl')
sys.path.insert(0, str(E148))
_s = importlib.util.spec_from_file_location('exp148_india', E148 / ('run_one_seed_india_infnum.py' if SITE == 'india' else 'run_one_seed_bd_infnum_freetake.py')); B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)
B.BOUNDS[0] = (np.log(0.05), np.log(6.0))   # as exp148/run_one_fit.py
NAMES = B.PARAM_NAMES + ['course_take']; BOUNDS = B.BOUNDS + [(B.T_FLOOR, 0.99)]
LO = np.array([b[0] for b in BOUNDS]); HI = np.array([b[1] for b in BOUNDS]); D = len(NAMES)
FIXTAKE = float(os.environ.get('FIXTAKE', 0.6)); LO[-1] = HI[-1] = FIXTAKE; DEFF = D - 1   # exp183: course take held fixed; the stretch-move factor uses the sampled dimension
SIG_LIT = np.array([0.61, 0.48, 0.33]); P_LIT = np.array([0.30, 0.28, 0.19]); MAT_LIT = 180.0; SD_SIGMA, SD_P, SD_MAT = 0.15, 0.10, 50.0
G = lambda v, mu, sd: -0.5 * ((v - mu) / sd) ** 2


def log_prior_lit(x):
    p, om = B.params_from_vec(x[:-1]); sg = np.asarray(p.sigma)[1:]; om = np.asarray(om, float)
    return float(sum(G(sg[i], SIG_LIT[i], SD_SIGMA) for i in range(3)) + sum(G(om[i], P_LIT[i], SD_P) for i in range(3)) + G(p.mat_mean_duration, MAT_LIT, SD_MAT))


def logp(x, prior='flat'):
    x = np.asarray(x, float)
    if np.any(x < LO) or np.any(x > HI): return -np.inf
    try: r = B.composite_logL(x)
    except Exception: return -np.inf
    if not np.isfinite(r[0]) or r[0] <= -1e5: return -np.inf
    return float(r[0] + (log_prior_lit(x) if prior == 'litprior' else 0.0))


def _eval(args): return logp(*args)


def starts(seed):
    rng = np.random.default_rng(seed); fits = [json.loads(l) for l in open(FITS)]
    centres = [np.array([f['best_params'][n] for n in NAMES], float) for f in fits]; centres.append(np.mean(centres, axis=0))
    rows = sorted((json.loads(l) for l in open(EXPS / ('59_india_ode_infnum_comparison/outputs/seed_runs.jsonl' if SITE == 'india' else '102_india_bangladesh_maternal_vaccine_interaction/outputs/seed_runs_bd_infnum_freetake.jsonl'))), key=lambda r: r.get('best_logL', r.get('joint_logL')))
    w = dict(rows[0]['best_params']); w.setdefault('course_take', 0.7); centres[3] = np.array([w[n] for n in NAMES], float)   # NENS = 4: ensemble 4 starts from the lowest-likelihood exp59 fit
    return centres, rng


def init_ensemble(centre, rng, nw, pool, prior):
    span = HI - LO; out = []
    while len(out) < nw:
        cand = np.clip(centre + 0.02 * span * rng.standard_normal((nw, D)), LO + 1e-6 * span, HI - 1e-6 * span)
        lp = pool.map(_eval, [(c, prior) for c in cand])
        out += [(c, l) for c, l in zip(cand, lp) if np.isfinite(l)]
    out = out[:nw]; return np.array([c for c, _ in out]), np.array([l for _, l in out])


if __name__ == '__main__':
    prior = sys.argv[1]; assert prior in ('flat', 'litprior'); steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    smoke = bool(os.environ.get('SMOKE')); NENS = int(os.environ.get('NENS', 4)); NW = int(os.environ.get('NW', 28)); steps = 3 if smoke else steps
    OUTD = pathlib.Path(os.environ.get('OUTDIR', HERE / 'outputs')); OUTD.mkdir(exist_ok=True, parents=True); ck = OUTD / f"chain_{'' if SITE == 'india' else SITE + '_'}{prior}{'_smoke' if smoke else ''}.npz"; t0 = time.time(); a = 2.0
    with mp.get_context('spawn').Pool(int(os.environ.get('WORKERS', 80))) as pool:
        centres, rng = starts(1801 if prior == 'flat' else 1802)
        if ck.exists():
            z = np.load(ck); chain, lps, done = z['chain'], z['logp'], int(z['done']); rng = np.random.default_rng(1800 + done); print('resuming at step', done, flush=True)
            if chain.shape[1] < steps: chain = np.concatenate([chain, np.zeros((NENS, steps - chain.shape[1], NW, D))], 1); lps = np.concatenate([lps, np.zeros((NENS, steps - lps.shape[1], NW))], 1)
        else:
            chain = np.zeros((NENS, steps, NW, D)); lps = np.zeros((NENS, steps, NW)); done = 0
            for e in range(NENS):
                x0, l0 = init_ensemble(centres[e], rng, NW, pool, prior); chain[e, 0] = x0; lps[e, 0] = l0
            done = 1; print(f'initialised {NENS} ensembles [{time.time() - t0:.0f}s]; start logp medians', np.round(np.median(lps[:, 0], axis=1), 1).tolist(), flush=True)
        for t in range(done, steps):
            cur = chain[:, t - 1].copy(); curl = lps[:, t - 1].copy(); acc = 0
            for half in (0, 1):
                idx = np.arange(NW) % 2 == half; oth = ~idx; props = []; zs = []; jobs = []
                for e in range(NENS):
                    n = int(idx.sum()); zz = ((a - 1) * rng.random(n) + 1) ** 2 / a; partner = cur[e][oth][rng.integers(0, int(oth.sum()), n)]
                    prop = partner + zz[:, None] * (cur[e][idx] - partner); props.append(prop); zs.append(zz); jobs += [(p, prior) for p in prop]
                lpn = np.array(pool.map(_eval, jobs)).reshape(NENS, -1)
                for e in range(NENS):
                    n = int(idx.sum()); loga = (DEFF - 1) * np.log(zs[e]) + lpn[e] - curl[e][idx]; ok = np.log(rng.random(n)) < loga
                    cur[e][np.where(idx)[0][ok]] = props[e][ok]; curl[e][np.where(idx)[0][ok]] = lpn[e][ok]; acc += int(ok.sum())
            chain[:, t] = cur; lps[:, t] = curl
            if t % 25 == 0 or t == steps - 1:
                np.savez(ck, chain=chain, logp=lps, done=t + 1, names=np.array(NAMES)); print(f'step {t + 1}/{steps} acc={acc / (NENS * NW):.2f} logp med={np.round(np.median(curl, axis=1), 1).tolist()} [{time.time() - t0:.0f}s]', flush=True)
    print('done', flush=True)
