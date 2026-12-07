"""Exp 172: summarise the six Hasso infnum refits against the shape-only (exp124) fits. Writes outputs/refit_table.csv and figures/refit_cost_and_anchor.png."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E124 = HERE.parent / '124_hasso_hospital_age_by_site/outputs'
SITES = ['malawi', 'india', 'bangladesh']; rows = ['site,variant,nh_logL,shape_only_best_logL,cost,beta,mat_mean_d,p_U,order_mult,anchor_VEs']; cost = {}; ve = {}
for s in SITES:
    best = max(json.loads(l)['joint_logL'] for l in open(E124 / f'fits_{s}_infnum_shape.jsonl'))
    for v in ('wide', 'tight'):
        r = json.loads(open(HERE / f'outputs/fits_{s}_infnum_{v}.jsonl').readline()); c = best - r['nh_logL']; cost[(s, v)] = c
        a = {k: r[k] for k in ('ve_its', 've_madhi', 've1', 've2') if k in r and r[k] == r[k]}; ve[(s, v)] = a
        rows.append(f"{s},{v},{r['nh_logL']:.2f},{best:.2f},{c:.2f},{np.exp(r['best_params']['log_base_beta']):.2f},{r['mat_mean_d']:.0f},{r['p_U']:.3f},{'/'.join(f'{x:.2f}' for x in r['order_mult'])},{';'.join(f'{k}={x:.3f}' for k, x in a.items())}")
(HERE / 'outputs/refit_table.csv').write_text('\n'.join(rows) + '\n'); print('\n'.join(rows))
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2)); w = 0.36
for j, v in enumerate(('wide', 'tight')): ax[0].bar(np.arange(3) + (j - .5) * w, [cost[(s, v)] for s in SITES], w, color=['#4C78A8', '#F58518'][j], label=f'{v} anchor')
ax[0].axhline(1.92, color='#999', ls=':'); ax[0].text(2.45, 2.3, '1.92 (one constraint)', ha='right', fontsize=8, color='#666'); ax[0].set_xticks(range(3)); ax[0].set_xticklabels([s.capitalize() for s in SITES]); ax[0].set_yscale('symlog', linthresh=1)
ax[0].set_ylabel('Case-age log-lik lost against the shape-only fit'); ax[0].set_title('Cost of the anchored fit at take 0.6', loc='left'); ax[0].legend(frameon=False)
T = [('Malawi\nITS <1y', 'malawi', 've_its', 0.37, (0.25, 0.47)), ('India\nTN 6-23m', 'india', 've1', 0.355, (0.355 - 1.96 * 0.036, 0.355 + 1.96 * 0.036)), ('Bangladesh\nPROVIDE Y1', 'bangladesh', 've1', 0.507, (0.507 - 1.96 * 0.0788, 0.507 + 1.96 * 0.0788))]
for i, (lab, s, k, tgt, ci) in enumerate(T):
    ax[1].add_patch(plt.Rectangle((i - .45, ci[0]), .9, ci[1] - ci[0], color='#ddd')); ax[1].plot([i - .45, i + .45], [tgt, tgt], color='#666', lw=1)
    for j, v in enumerate(('wide', 'tight')): ax[1].plot(i + (j - .5) * 0.3, ve[(s, v)][k], 'o', color=['#4C78A8', '#F58518'][j], ms=9)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels([t[0] for t in T]); ax[1].set_ylabel('Fitted anchor VE'); ax[1].set_ylim(0, 0.75); ax[1].set_title('Anchor VE reached (grey = target 95% interval)', loc='left')
for a in ax:
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(HERE / 'figures/refit_cost_and_anchor.png', dpi=150)
