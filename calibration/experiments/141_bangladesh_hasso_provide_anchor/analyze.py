"""Exp 141: summary table and figure for the Hasso Bangladesh fits with the PROVIDE two-window anchor and course take fixed at 0.7."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E124 = HERE.parent / '124_hasso_hospital_age_by_site/outputs'
MODELS = ['infage', 'agebinned', 'infnum', 'mono']; rows = []; best = {}
for m in MODELS:
    best[m] = max(json.loads(l)['joint_logL'] for l in open(E124 / f'fits_bangladesh_{m}_shape.jsonl'))
    for l in open(HERE / f'outputs/fits_bangladesh_{m}_provide.jsonl'):
        r = json.loads(l); rows.append(dict(model=m, seed=r['seed'], nh=r['nh_logL'], d_nh=r['nh_logL'] - best[m], ve1=r['ve1'], ve2=r['ve2'], p_U=r['p_U'], mat_d=r['mat_mean_d'], ve_ll=r['ve1_ll'] + r['ve2_ll'], order_mult=r['order_mult']))
D = pd.DataFrame(rows); D.to_csv(HERE / 'outputs/provide_anchor_fits.csv', index=False)
fig, ax = plt.subplots(1, 4, figsize=(17, 4.6)); C = dict(infage='C2', agebinned='C0', infnum='C1', mono='C3'); x = {m: i for i, m in enumerate(MODELS)}
for m in MODELS:
    q = D[D.model == m]; xs = x[m] + np.linspace(-0.12, 0.12, len(q))
    ax[0].scatter(xs, q.ve1, color=C[m]); ax[1].scatter(xs, q.ve2, color=C[m]); ax[2].scatter(xs, q.d_nh, color=C[m]); ax[3].scatter(xs, q.mat_d, color=C[m])
ax[0].axhspan(0.507 - 0.0788, 0.507 + 0.0788, color='k', alpha=0.15); ax[0].axhline(0.507, color='k', lw=0.8); ax[0].set_title('Year-1 VE (18 wk-12 m); band = target +/- 1 SE')
ax[1].axhspan(0.244 - 0.1574, 0.244 + 0.1574, color='k', alpha=0.15); ax[1].axhline(0.244, color='k', lw=0.8); ax[1].set_title('Year-2 VE (12-24 m); band = target +/- 1 SE')
ax[2].axhline(0, color='k', lw=0.8); ax[2].set_title('case-age logL minus best exp124 fit (same structure)'); ax[3].set_title('fitted maternal duration (d)')
for a in ax: a.set_xticks(range(4)); a.set_xticklabels(MODELS); a.grid(alpha=0.25)
fig.suptitle('Hasso Bangladesh fits with the PROVIDE anchor, course take fixed at 0.7 (3 seeds per structure)', fontsize=10); plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig(HERE / 'figures/provide_anchor_fits.png', dpi=130)
L = ['model seed | case-age logL (change vs exp124 best) | VE1 | VE2 | per-dose p_U | maternal d | VE log-penalty | order_mult']
for _, r in D.iterrows(): L.append(f"{r.model:9s} {r.seed} | {r.nh:.2f} ({r.d_nh:+.2f}) | {r.ve1:.3f} | {r.ve2:.3f} | {r.p_U:.3f} | {r.mat_d:.0f} | {r.ve_ll:.2f} | {[round(v, 2) for v in r.order_mult]}")
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
