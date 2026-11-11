"""Exp 127: Hasso Malawi fits with the ITS population-VE anchor, against exp124 (no anchor)."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; rd = lambda p: [json.loads(l) for l in open(p)]
MODELS = ['infage', 'agebinned', 'infnum', 'mono']; L = []; fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for i, m in enumerate(MODELS):
    f = rd(HERE / f'outputs/fits_malawi_{m}_its.jsonl'); o = rd(HERE.parent / f'124_hasso_hospital_age_by_site/outputs/fits_malawi_{m}_shape.jsonl'); b = max(r['joint_logL'] for r in o)
    for r in f:
        L.append(f"{m:9s} seed {r['seed']} joint {r['joint_logL']:.2f} shape {r['nh_logL']:.2f} (exp124 best {b:.2f}, shape change {r['nh_logL'] - b:+.2f}) popVE<12m {100 * r['ve']:.1f}% mat {r['mat_mean_d']:.0f} d nit {r['nit']} wall {r['wall_s'] / 60:.0f} min")
        ax[0].scatter(i, 100 * r['ve'], color='C2', s=28, label='anchored (exp127)' if i == 0 and r is f[0] else None); ax[1].scatter(i, r['nh_logL'] - b, color='C2', s=28)
ax[0].axhspan(25, 47, color='k', alpha=0.12); ax[0].axhline(37, color='k', lw=0.8); ax[0].set_ylabel('<12 m population symptomatic VE (%)'); ax[0].set_title('fitted VE vs ITS 37% (25-47)', fontsize=9)
ax[1].axhline(0, color='k', lw=0.8); ax[1].set_ylabel('shape logL minus exp124 best'); ax[1].set_title('cost of the anchor in the case-age fit', fontsize=9)
for a in ax: a.set_xticks(range(4)); a.set_xticklabels(MODELS)
plt.tight_layout(); plt.savefig(HERE / 'figures/its_anchor_fits.png', dpi=130); (HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
