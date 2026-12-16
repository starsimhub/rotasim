"""Summarises outputs/parity_*.npz: |dlogL| distribution, feasibility agreement, disagreement cases."""
import sys, numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
ref = d['ref'][:, 0]; fa = d['fast'][:, 0]
m = lambda v: np.where(np.isfinite(v) & (v > -1e5), v, -np.inf)
r, f = m(ref), m(fa)
N = len(r); fr, ff = np.isfinite(r), np.isfinite(f)
print(f'N={N}  ref feasible {fr.sum()} ({fr.mean():.1%})  fast feasible {ff.sum()}  disagree {(fr != ff).sum()}')
print('fast reasons:', {k: int(v) for k, v in zip(*np.unique(d['fast_reason'], return_counts=True))})
print('ref exceptions:', {k: int(v) for k, v in zip(*np.unique(d['ref_exc'], return_counts=True))})
both = fr & ff
dl = np.abs(f[both] - r[both])
print('|dlogL| both feasible: max %.3e  p99 %.3e  p95 %.3e  median %.3e' % (dl.max(), np.quantile(dl, .99), np.quantile(dl, .95), np.median(dl)))
for thr in (1e-6, 1e-4, 1e-2, 1, 10):
    print(f'  n with |dlogL|>{thr:g}: {(dl > thr).sum()}')
rel_foi = np.abs(d['fast_foi'] / d['ref_foi'] - 1)
okf = np.isfinite(rel_foi)
print('rel foi diff: max %.2e  p99 %.2e  median %.2e' % (np.nanmax(rel_foi), np.nanquantile(rel_foi, .99), np.nanmedian(rel_foi)))
print('sign changes of root function:', {int(k): int(v) for k, v in zip(*np.unique(d['n_sign_changes'], return_counts=True))})
print('timing: ref median %.3f s (max %.2f)  fast median %.2f ms (max %.1f)' % (np.median(d['t_ref']), d['t_ref'].max(), 1e3 * np.median(d['t_fast']), 1e3 * d['t_fast'].max()))
# where do logL diffs come from? relation with foi
idx = np.where(both)[0]; big = idx[dl > 1e-4]
print('\nlargest disagreements (both feasible): ref, fast, dlogL, foi_ref, foi_fast, relfoi')
for i in big[np.argsort(-np.abs(f[big] - r[big]))][:12]:
    print('  %10.3f %10.3f %9.2e  %.3e %.3e %.2e' % (r[i], f[i], f[i] - r[i], d['ref_foi'][i], d['fast_foi'][i], rel_foi[i]))
print('\nfeasibility disagreements: ref, fast, fast_reason, ref_foi, R0-ish at lam->0')
for i in np.where(fr != ff)[0]:
    print('  ', ref[i], fa[i], d['fast_reason'][i], '%.3e' % d['ref_foi'][i], '%.3f' % d['R_at_zero'][i])
# best-region parity: logL > -300
top = both & (r > -320)
print('\nlogL > -320: n=%d, max |dlogL| %.2e' % (top.sum(), np.abs(f[top] - r[top]).max() if top.any() else np.nan))
# foi binned error
for lo, hi in ((0, 5e-4), (5e-4, 1e-3), (1e-3, 3e-3), (3e-3, 1)):
    s = both & (d['ref_foi'] >= lo) & (d['ref_foi'] < hi)
    if s.any(): print(f'ref foi in [{lo:g},{hi:g}): n={s.sum()} max|dlogL|={np.abs(f[s]-r[s]).max():.2e} max relfoi={rel_foi[s].max():.2e}')
