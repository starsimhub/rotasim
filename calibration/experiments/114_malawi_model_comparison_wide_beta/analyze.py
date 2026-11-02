"""Exp 114: Malawi symptom-structure comparison with base_beta upper bound widened from 1.5 to 6.0 (m = 0.43); compared against exp112."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E112 = HERE.parent / '112_malawi_model_comparison_converged/outputs'
MODELS = ['infnum', 'infage', 'mono', 'agebinned']; LAB = {'infnum': 'infnum\n(12 params)', 'infage': 'infnum+age\n(14)', 'mono': 'monotone\ninfnum (12)', 'agebinned': 'age_binned\n(12)'}
rd = lambda p: [json.loads(l) for l in open(p)]
F = {(m, md): rd(HERE / f'outputs/fits_{m}_{md}.jsonl') for m in MODELS for md in ('ve', 'shape')}
O = {(m, md): rd(E112 / f'fits_{m}_{md}.jsonl') for m in MODELS for md in ('ve', 'shape')}
bb = lambda r: float(np.exp(r['best_params']['log_base_beta']))
L = []; K = {m: F[(m, 've')][0]['n_params'] for m in MODELS}
for md in ('ve', 'shape'):
    L.append(f'--- {md} mode: best logL, 3 seeds (spread) | exp112 best (1.5 bound) | change ---')
    best = {m: max(r['joint_logL'] for r in F[(m, md)]) for m in MODELS}
    for m in MODELS:
        s = sorted(r['joint_logL'] for r in F[(m, md)]); o = max(r['joint_logL'] for r in O[(m, md)])
        L.append(f'{m:10s} {best[m]:.2f} (spread {s[-1]-s[0]:.2f}) | {o:.2f} | {best[m]-o:+.2f}')
    L.append('gaps to infnum+age (logL): ' + ', '.join(f'{m} {best[m]-best["infage"]:+.2f}' for m in MODELS if m != 'infage'))
    L.append('base_beta per seed: ' + '; '.join(f'{m} ' + '/'.join(f'{bb(r):.3f}' for r in sorted(F[(m, md)], key=lambda r: r['seed'])) for m in MODELS))
L.append('--- ve mode best fits (exp114) ---')
for m in MODELS:
    r = max(F[(m, 've')], key=lambda r: r['joint_logL']); b = r['best_params']
    L.append(f"{m:10s} VE {r['ve']:.3f} p_U {r['p_U']:.3f} mat {r['mat_mean_d']:.0f}d sus(1,r2,r3) {[round(b[k],2) for k in ('sus_after_1','sus_r2','sus_r3')]} base_beta {bb(r):.3f} "
             f"order_mult {[round(x,2) for x in r['order_mult']]}")
L.append('upper bound of base_beta: exp112 1.50, exp114 6.00')
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4)); x = np.arange(4)
for j, md in enumerate(('ve', 'shape')):
    for i, m in enumerate(MODELS):
        ax[0].scatter([i + (j - 0.5) * 0.25] * 3, [r['joint_logL'] for r in F[(m, md)]], color=f'C{j}', s=22, label=('exp114 ' + md) if i == 0 else None)
        ax[0].scatter([i + (j - 0.5) * 0.25] * 3, [r['joint_logL'] for r in O[(m, md)]], color=f'C{j}', marker='x', s=18, alpha=0.5, label=('exp112 ' + md) if i == 0 else None)
        ax[1].scatter([i + (j - 0.5) * 0.25] * 3, [bb(r) for r in F[(m, md)]], color=f'C{j}', s=22, label=md if i == 0 else None)
ax[0].set_xticks(x); ax[0].set_xticklabels([LAB[m] for m in MODELS], fontsize=8); ax[0].set_ylabel('logL'); ax[0].set_title('Wide base_beta bound (dots) vs exp112 (x)'); ax[0].legend(fontsize=7)
ax[1].axhline(1.5, color='k', ls='--', lw=0.8); ax[1].set_xticks(x); ax[1].set_xticklabels([LAB[m] for m in MODELS], fontsize=8); ax[1].set_ylabel('fitted base_beta'); ax[1].set_title('Fitted base_beta (dashed: exp112 bound 1.5)'); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(HERE / 'figures/wide_beta_comparison.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
