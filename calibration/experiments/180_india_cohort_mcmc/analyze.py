"""Exp 180 analysis: convergence (split R-hat across ensembles, integrated autocorrelation time) and posterior summaries of the India cohort MCMC. Usage: analyze.py [burn_frac]. Reads outputs/chain_{flat,litprior}.npz; writes outputs/posterior_summary_<prior>.csv, outputs/convergence_<prior>.csv, outputs/posterior_samples_<prior>.npy (thinned, pooled), figures/posterior_<prior>.png, figures/corr_flat.png."""
import sys, pathlib, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; H = pathlib.Path(os.environ.get('OUTBASE', pathlib.Path(__file__).resolve().parent)); SITEP = os.environ.get('SITEP', ''); BURN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5


def rhat(x):  # x[chain, step]; split each chain in two
    n = x.shape[1] // 2; c = np.concatenate([x[:, :n], x[:, n:2 * n]], 0); m = c.mean(1); w = c.var(1, ddof=1).mean(); b = n * m.var(ddof=1)
    return float(np.sqrt(((n - 1) / n * w + b / n) / w))


def iat(x):  # integrated autocorrelation time of a 1-D series (Sokal window)
    x = x - x.mean(); n = len(x); f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]; tau = 2 * np.cumsum(ac) - 1
    w = np.arange(n) < 5 * tau; k = np.argmax(~w) if (~w).any() else n - 1; return float(tau[k])


for prior in ('flat', 'litprior'):
    f = H / f'outputs/chain_{SITEP}{prior}.npz'
    if not f.exists(): continue
    z = np.load(f); done = int(z['done']); ch = z['chain'][:, :done]; lp = z['logp'][:, :done]; names = [str(s) for s in z['names']]; ne, ns, nw, d = ch.shape; b = int(BURN * ns); post = ch[:, b:]
    mean_w = post.mean(2)   # ensemble-mean of walkers per step, [ens, step, dim]
    rows = []
    for j, nm in enumerate(names):
        pooled = post[..., j].reshape(-1); q = np.percentile(pooled, [2.5, 5, 50, 95, 97.5]); tau = np.mean([iat(mean_w[e, :, j]) for e in range(ne)]); ess = ne * nw * (ns - b) / max(tau, 1.0) / nw   # ess in units of independent ensemble-mean draws
        rows.append(dict(param=nm, rhat=rhat(mean_w[:, :, j]), iat_steps=tau, ess_approx=ne * (ns - b) / tau, p2_5=q[0], p5=q[1], median=q[2], p95=q[3], p97_5=q[4], lo=pd.NA, width90_of_range=(q[3] - q[1]) / 1.0))
    T = pd.DataFrame(rows); import importlib.util, os
    # range widths from bounds saved in names order: recompute from mcmc module bounds without importing the heavy model
    BND = dict(log_base_beta=(np.log(0.05), np.log(6.0)), sus_after_1=(0.1, 1.0), sus_r2=(0, 1), sus_r3=(0, 1), log_titer_median=(np.log(4), np.log(60)), titer_gsd=(1.3, 3.5), titer_half_life_days=(25, 70), hill_slope=(1.5, 8), maternal_efficacy=(0.5, 0.99), p_symp_order1=(0, 1), p_symp_order2=(0, 1), p_symp_order3plus=(0, 1), course_take=(0.2, 0.99))
    T['width90_of_range'] = [(r.p95 - r.p5) / (BND[r.param][1] - BND[r.param][0]) for r in T.itertuples()]; T = T.drop(columns='lo')
    T.round(4).to_csv(H / f'outputs/posterior_summary_{prior}.csv', index=False)
    thin = max(1, (ns - b) // 200); samples = post[:, ::thin].reshape(-1, d); np.save(H / f'outputs/posterior_samples_{prior}.npy', samples)
    print(f'== {prior}: steps {ns}, burn {b}, ensembles {ne}, walkers {nw}; logp median (last half) {np.round(np.median(lp[:, b:], axis=(1, 2)), 1).tolist()}'); print(T.round(3).to_string(index=False))
    fig, ax = plt.subplots(3, 5, figsize=(16, 8)); ax = ax.ravel()
    for j, nm in enumerate(names):
        for e in range(ne): ax[j].hist(post[e, ::5, :, j].reshape(-1), bins=40, histtype='step', density=True, label=f'ens {e + 1}')
        ax[j].set_title(f'{nm}  (R-hat {T.rhat[j]:.2f})', fontsize=9)
    ax[0].legend(fontsize=7); ax[-2].plot(np.median(lp, axis=2).T); ax[-2].set_title('median logp by ensemble', fontsize=9); ax[-1].axis('off'); fig.tight_layout(); fig.savefig(H / f'figures/posterior_{prior}.png', dpi=110); plt.close(fig)
    if prior == 'flat':
        C = np.corrcoef(samples.T); fig, a = plt.subplots(figsize=(7, 6)); im = a.imshow(C, cmap='RdBu_r', vmin=-1, vmax=1); a.set_xticks(range(d)); a.set_yticks(range(d)); a.set_xticklabels(names, rotation=90, fontsize=7); a.set_yticklabels(names, fontsize=7); fig.colorbar(im); a.set_title('Posterior correlation (flat priors)'); fig.tight_layout(); fig.savefig(H / 'figures/corr_flat.png', dpi=110); plt.close(fig)
        pd.DataFrame(C, index=names, columns=names).round(2).to_csv(H / 'outputs/posterior_corr_flat.csv')
