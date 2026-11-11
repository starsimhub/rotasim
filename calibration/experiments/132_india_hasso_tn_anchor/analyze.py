"""Exp 132: Hasso India refit with the exp102 TN anchor (take free): VE hit, fitted take, shape cost vs exp124, parameters."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EX = HERE.parent
M = ['infage', 'agebinned', 'infnum', 'mono']; L = ['model seed | joint nh(shape part) | exp124 best nh | cost | VE(6-23m) | fitted take | mat d | sus_after_1 sus_r2 sus_r3 | symp1/2/3+ (order) ']
fits = {m: [json.loads(l) for l in open(HERE / f'outputs/fits_india_{m}_tn.jsonl')] for m in M}
base = {m: [json.loads(l) for l in open(EX / f'124_hasso_hospital_age_by_site/outputs/fits_india_{m}_shape.jsonl')] for m in M}
for m in M:
    b0 = max(r['joint_logL'] for r in base[m])
    for r in fits[m]:
        bp = r['best_params']; L.append(f"{m:9s} {r['seed']} | {r['joint_logL']:.2f} {r['nh_logL']:.2f} | {b0:.2f} | {b0 - r['nh_logL']:+.2f} | {r['ve1']:.3f} | {r['course_take']:.2f} | {r['mat_mean_d']:.0f} | {bp['sus_after_1']:.2f} {bp['sus_r2']:.2f} {bp['sus_r3']:.2f} | {[round(x, 2) for x in r['order_mult']]}")
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
fig, ax = plt.subplots(1, 3, figsize=(14, 4)); col = dict(zip(M, ['C0', 'C1', 'C3', 'C2']))
for i, m in enumerate(M):
    for r in fits[m]:
        ax[0].scatter(i, r['nh_logL'] - max(x['joint_logL'] for x in base[m]), color=col[m]); ax[1].scatter(i, r['course_take'], color=col[m]); ax[2].scatter(i, r['mat_mean_d'], color=col[m])
for a, t in zip(ax, ['shape logL change vs exp124 best (TN-anchored minus unanchored)', 'fitted course take (3-dose)', 'maternal duration (d)']): a.set_xticks(range(4)); a.set_xticklabels(M); a.set_title(t, fontsize=9); a.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(HERE / 'figures/tn_anchor_fits.png', dpi=130)
