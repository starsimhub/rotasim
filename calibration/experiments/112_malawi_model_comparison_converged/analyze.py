"""Exp 112: converged comparison of the four Malawi symptom structures (m = 0.43)."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E101 = HERE.parent / '101_malawi_maternal_vaccine_interaction/outputs'
MODELS = ['infnum', 'infage', 'mono', 'agebinned']; LAB = {'infnum': 'infnum\n(12 params)', 'infage': 'infnum+age\n(14)', 'mono': 'monotone\ninfnum (12)', 'agebinned': 'age_binned\n(12)'}
rd = lambda p: [json.loads(l) for l in open(p)]
F = {(m, md): rd(HERE / f'outputs/fits_{m}_{md}.jsonl') for m in MODELS for md in ('ve', 'shape')}
O = {(m, md): rd(E101 / f'seed_runs_{m}_{md}_m043.jsonl') for m in MODELS for md in ('ve', 'shape')}
L = []; K = {m: F[(m, 've')][0]['n_params'] for m in MODELS}
for md in ('ve', 'shape'):
    L.append(f'--- {md} mode: best logL (3 seeds, spread) | exp101 best (6 seeds) | gain | AIC (2k - 2 logL) ---')
    best = {m: max(r['joint_logL'] for r in F[(m, md)]) for m in MODELS}
    for m in MODELS:
        s = sorted(r['joint_logL'] for r in F[(m, md)])
        L.append(f'{m:10s} k={K[m]}  {best[m]:.2f} (spread {s[-1]-s[0]:.2f}) | {max(r["joint_logL"] for r in O[(m, md)]):.2f} | {best[m]-max(r["joint_logL"] for r in O[(m, md)]):+.2f} | AIC {2*K[m]-2*best[m]:.1f}')
    L.append('gaps to infnum+age (logL): ' + ', '.join(f'{m} {best[m]-best["infage"]:+.2f}' for m in MODELS if m != 'infage'))
L.append('--- ve mode best fits ---')
for m in MODELS:
    r = max(F[(m, 've')], key=lambda r: r['joint_logL']); b = r['best_params']
    L.append(f"{m:10s} VE {r['ve']:.3f} p_U {r['p_U']:.3f} mat {r['mat_mean_d']:.0f}d sus(1,r2,r3) {[round(b[k],2) for k in ('sus_after_1','sus_r2','sus_r3')]} base_beta {np.exp(b['log_base_beta']):.3f} "
             f"maternal_eff {b['maternal_efficacy']:.2f} p_age {[round(v,2) for v in r['p_symp_age'].values()]} order_mult {[round(x,2) for x in r['order_mult']]}")
L.append('upper bound of base_beta: 1.50')
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4)); x = np.arange(4)
for a, md, off in ((ax[0], 've', 0), (ax[0], 'shape', 1)):
    pass
for j, md in enumerate(('ve', 'shape')):
    for i, m in enumerate(MODELS):
        ax[0].scatter([i + (j - 0.5) * 0.25] * 3, [r['joint_logL'] for r in F[(m, md)]], color=f'C{j}', s=22, label=('exp112 ' + md) if i == 0 else None)
        ax[0].scatter([i + (j - 0.5) * 0.25] * len(O[(m, md)]), [r['joint_logL'] for r in O[(m, md)]], color=f'C{j}', marker='x', s=18, alpha=0.5, label=('exp101 ' + md) if i == 0 else None)
ax[0].set_xticks(x); ax[0].set_xticklabels([LAB[m] for m in MODELS], fontsize=8); ax[0].set_ylabel('logL'); ax[0].set_title('Converged fits (dots) vs exp101 fits (x)'); ax[0].legend(fontsize=7)
best = {m: max(F[(m, 've')], key=lambda r: r['joint_logL']) for m in MODELS}
ax[1].bar(x, [100 * best[m]['ve'] for m in MODELS], color='C2'); ax[1].axhspan(100 * (0.494 - 1.96 * 0.125), 100 * (0.494 + 1.96 * 0.125), color='C1', alpha=0.15); ax[1].axhline(49.4, color='C1')
ax[1].set_xticks(x); ax[1].set_xticklabels([LAB[m] for m in MODELS], fontsize=8); ax[1].set_ylabel('cohort VE (%)'); ax[1].set_title('Fitted cohort VE (band: Madhi 95% CI)')
ax[2].bar(x, [best[m]['mat_mean_d'] for m in MODELS], color='C4'); ax[2].set_xticks(x); ax[2].set_xticklabels([LAB[m] for m in MODELS], fontsize=8); ax[2].set_ylabel('mean maternal duration (d)'); ax[2].set_title('Fitted maternal protection duration')
plt.tight_layout(); plt.savefig(HERE / 'figures/model_comparison.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
