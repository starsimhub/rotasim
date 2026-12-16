"""Re-scores the draws of a parity_*.npz with fast.composite_logL in another phase-1 mode (reference values reused).
Usage: parity_mode.py <npz> <mode: eq|lsoda|integrate> [WORKERS]. Writes <npz>_<mode>.npy (fast logL, seconds)."""
import os, sys, time, pathlib
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
import multiprocessing as mp
MODE = sys.argv[2]


def work(x):
    import warnings; warnings.filterwarnings('ignore')
    import fast as F
    t = time.perf_counter()
    try:
        v = F.composite_logL(x, phase1=MODE)[0]
    except Exception:
        v = np.nan
    return v, time.perf_counter() - t


if __name__ == '__main__':
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    d = np.load(sys.argv[1], allow_pickle=True); W = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    with mp.get_context('fork').Pool(W, initializer=lambda m: globals().__setitem__('MODE', m), initargs=(MODE,)) as pool:
        R = np.array(pool.map(work, list(d['x']), chunksize=4))
    np.save(sys.argv[1].replace('.npz', f'_{MODE}.npy'), R)
    m = lambda v: np.where(np.isfinite(v) & (v > -1e5), v, -np.inf)
    r, f = m(d['ref'][:, 0]), m(R[:, 0])
    both = np.isfinite(r) & np.isfinite(f); dl = np.abs(f[both] - r[both])
    print(f'{sys.argv[1]} mode={MODE}: N={len(r)} feasibility disagreements {(np.isfinite(r) != np.isfinite(f)).sum()} '
          f'(ref-only {(np.isfinite(r) & ~np.isfinite(f)).sum()}, fast-only {(~np.isfinite(r) & np.isfinite(f)).sum()})')
    print('  |dlogL|: max %.2e p99 %.2e p95 %.2e median %.2e; n>1e-4: %d, n>0.01: %d, n>1: %d' % (dl.max(), np.quantile(dl, .99), np.quantile(dl, .95), np.median(dl), (dl > 1e-4).sum(), (dl > .01).sum(), (dl > 1).sum()))
    print('  seconds per eval: median %.4f max %.3f' % (np.median(R[:, 1]), R[:, 1].max()))
