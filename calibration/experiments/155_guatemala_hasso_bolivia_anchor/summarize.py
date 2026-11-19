"""Exp 155 summary: tabulate outputs/fits_guatemala_*_litprior.jsonl and plot seed agreement. Writes outputs/analysis.txt and figures/seed_agreement.png."""
import json, pathlib
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; (HERE / 'figures').mkdir(exist_ok=True)
M = ('infnum', 'agebinned')
rows = {m: [json.loads(l) for l in open(HERE / f'outputs/fits_guatemala_{m}_litprior.jsonl')] for m in M}
out = ['model seed | objective | case-age logL (91 pseudo-cases) | log_prior | ve1 ve2 (anchor windows) | p_U | mat_d | base_beta | sigma | order_mult | age_weights | wall_s']
for m in M:
    for r in rows[m]:
        e = r['extras']
        out.append(f"{m} {r['seed']} | {r['objective']:.2f} | {r['nh_logL']:.2f} | {r['log_prior']:.2f} | {e['ve1']:.3f} {e['ve2']:.3f} | {e['p_U']:.3f} | {r['mat_mean_d']:.1f} | {r['base_beta']:.3f} | "
                   f"{np.round(r['sigma'], 3).tolist()} | {None if r['order_mult'] is None else np.round(r['order_mult'], 3).tolist()} | {None if r['age_weights'] is None else np.round(r['age_weights'], 3).tolist()} | {r['wall_s']:.0f}")
bi, ba = max(rows['infnum'], key=lambda r: r['objective']), max(rows['agebinned'], key=lambda r: r['objective'])
out.append(f"best infnum {bi['objective']:.2f}, best agebinned {ba['objective']:.2f}, infnum - agebinned = {bi['objective'] - ba['objective']:+.2f}")
out.append(f"agebinned seed spread: objective {min(r['objective'] for r in rows['agebinned']):.2f} to {max(r['objective'] for r in rows['agebinned']):.2f}; "
           f"base_beta {min(r['base_beta'] for r in rows['agebinned']):.2f} to {max(r['base_beta'] for r in rows['agebinned']):.2f}")
out.append(f"infnum seed spread: objective {min(r['objective'] for r in rows['infnum']):.3f} to {max(r['objective'] for r in rows['infnum']):.3f}")
(HERE / 'outputs/analysis.txt').write_text('\n'.join(out) + '\n'); print('\n'.join(out))

fig, ax = plt.subplots(1, 4, figsize=(15, 3.8)); col = {'infnum': '#1f77b4', 'agebinned': '#d62728'}
for xi, m in enumerate(M):
    s = [r['seed'] for r in rows[m]]
    ax[0].scatter([xi] * 3, [r['objective'] for r in rows[m]], color=col[m]); ax[1].scatter([xi] * 3, [r['base_beta'] for r in rows[m]], color=col[m])
    ax[2].scatter([xi] * 3, [r['extras']['ve1'] for r in rows[m]], color=col[m], marker='o', label='ve1' if xi == 0 else None)
    ax[2].scatter([xi + 0.15] * 3, [r['extras']['ve2'] for r in rows[m]], color=col[m], marker='^', label='ve2' if xi == 0 else None)
    for r in rows[m]: ax[3].plot([1, 2, 3], r['sigma'][1:], color=col[m], marker='o', alpha=0.7)
ax[3].plot([1, 2, 3], [0.61, 0.48, 0.33], 'k--', label='literature prior mean')
for a, t in zip(ax, ('objective (higher better)', 'base_beta', 'model VE at the two anchor windows', 'sigma by infection order')): a.set_title(t, fontsize=9)
for a in ax[:3]: a.set_xticks([0, 1]); a.set_xticklabels(M); a.set_xlim(-0.5, 1.6)
ax[1].set_yscale('log'); ax[2].axhline(0.64, ls=':', c='gray'); ax[2].axhline(0.72, ls=':', c='gray'); ax[2].legend(fontsize=7); ax[3].set_xticks([1, 2, 3]); ax[3].legend(fontsize=7)
fig.suptitle('Exp 155: Guatemala Hasso + Bolivia VE anchor, 3 seeds per structure (gray dotted: Bolivia 64% and 72%)'); fig.tight_layout()
fig.savefig(HERE / 'figures/seed_agreement.png', dpi=130)
