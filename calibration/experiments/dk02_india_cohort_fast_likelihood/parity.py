"""Parity of fast.composite_logL against the reference at uniform prior draws (exp180 flat box), or at N rows drawn
from a sample file (SAMPLES=path.npy, e.g. exp180 posterior_samples_flat.npy).
Usage: [SAMPLES=...] parity.py N SEED [WORKERS]. Writes outputs/parity_<tag><seed>_<N>.npz."""
import os, sys, time, pathlib
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
import multiprocessing as mp

HERE = pathlib.Path(__file__).resolve().parent


def work(x):
    import warnings; warnings.filterwarnings('ignore')
    import fast as F
    from ref import B
    cap = {}
    orig = B.model_predict
    def wrapped(xx):
        r = orig(xx); cap['pred'] = r; return r
    B.model_predict = wrapped
    out = dict(x=x)
    t = time.perf_counter()
    try:
        r = B.composite_logL(x); out['ref_exc'] = ''
    except Exception as e:
        r = (np.nan,) * 4; out['ref_exc'] = type(e).__name__
    out['t_ref'] = time.perf_counter() - t
    out['ref'] = np.array(r, float)
    out['ref_foi'] = cap['pred']['foi_eq'] if 'pred' in cap else np.nan
    B.model_predict = orig
    t = time.perf_counter()
    f, info = F.composite_logL(x, return_parts=True)
    out['t_fast'] = time.perf_counter() - t
    out['fast'] = np.array(f, float); out['fast_reason'] = info['reason']; out['fast_foi'] = info.get('foi', np.nan)
    # root uniqueness: sign changes of log(implied/trial) on a log grid
    p, _ = B.params_from_vec(x[:-1])
    lam = np.exp(np.linspace(np.log(7 * p.base_beta * 1e-12), np.log(7 * p.base_beta), 400))
    h = np.log(F.implied_foi(p, lam)) - np.log(lam)
    out['n_sign_changes'] = int(np.sum(np.sign(h[1:]) != np.sign(h[:-1])))
    out['R_at_zero'] = float(np.exp(h[0]))
    return out


if __name__ == '__main__':
    N, seed = int(sys.argv[1]), int(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    sys.path.insert(0, str(HERE))
    from ref import LO, HI
    rng = np.random.default_rng(seed)
    X = LO + rng.random((N, len(LO))) * (HI - LO)
    tag = ''
    if os.environ.get('SAMPLES'):
        S = np.load(os.environ['SAMPLES']); X = S[rng.choice(len(S), N, replace=False)]; tag = 'post_'
    t0 = time.time()
    with mp.get_context('spawn').Pool(W) as pool:
        res = []
        for i, r in enumerate(pool.imap(work, list(X), chunksize=2)):
            res.append(r)
            if (i + 1) % 100 == 0:
                print(f'{i + 1}/{N} [{time.time() - t0:.0f}s]', flush=True)
    keys = res[0].keys()
    d = {k: np.array([r[k] for r in res]) for k in keys}
    (HERE / 'outputs').mkdir(exist_ok=True)
    np.savez(HERE / 'outputs' / f'parity_{tag}{seed}_{N}.npz', **d)
    print('done', time.time() - t0)
