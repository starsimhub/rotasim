"""Exp 128 add-on: overlay <2y symptomatic VE (no booster -> blind booster) and the booster increment by structure and fit source, at each fit's own fitted parameters (take 0.6, FOI x1)."""
import pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
df = pd.read_csv(HERE / 'outputs/ve_results_all.csv'); b = df[(df.kind == 'boost') & (df.foi == 1.0) & np.isclose(df['T'], 0.6)]
SRC = ['detailed_ve', 'hasso_shape', 'hasso_its']; MODELS = ['infage', 'agebinned', 'infnum', 'mono']
LAB = {'detailed_ve': 'detailed data, Madhi anchor (exp114)', 'hasso_shape': 'Hasso curve, unanchored (exp124)', 'hasso_its': 'Hasso curve, ITS anchor (exp127)'}
col = dict(zip(SRC, ['C0', 'C3', 'C2'])); off = dict(zip(SRC, [-0.22, 0, 0.22])); mk = {'6mo': 'o', '9mo': 's'}
oc = 'ir_symp_<2y'; lines = []
fig, ax = plt.subplots(2, 2, figsize=(13, 9), sharey='row')
for j, cov in enumerate((0.664, 0.89)):
    A, B = ax[0, j], ax[1, j]
    for s in SRC:
        for i, m in enumerate(MODELS):
            g = b[(b.model == m) & (b.src == s) & np.isclose(b['cov'], cov)]
            for t in ('6mo', '9mo'):
                gt = g[g.timing == t]; no = gt[gt.scen == 'none'].set_index('seed')[oc]; bl = gt[gt.scen == 'blind'].set_index('seed')[oc]; inc = (bl - no).dropna()
                x = i + off[s] + (0.05 if t == '9mo' else -0.05)
                for sd in inc.index:
                    A.plot([x, x], [100 * no[sd], 100 * bl[sd]], color=col[s], lw=1, alpha=0.5)
                    A.scatter([x], [100 * no[sd]], color=col[s], s=14, marker='_'); A.scatter([x], [100 * bl[sd]], color=col[s], s=26, marker=mk[t], facecolor='none' if t == '6mo' else col[s])
                    B.scatter([x], [100 * inc[sd]], color=col[s], s=26, marker=mk[t], facecolor='none' if t == '6mo' else col[s])
                lines.append(f'cov {cov} {m:9s} {s:12s} {t}: none {100*no.median():.1f} -> blind {100*bl.median():.1f} (+{100*inc.median():.1f}) n={len(inc)}')
    A.set_title(f'<2y symptomatic VE: no booster (dash) to blind booster (marker), primary coverage {cov}', fontsize=9); B.set_title(f'Blind booster increment (points), primary coverage {cov}', fontsize=9)
    for a in (A, B): a.set_xticks(range(4)); a.set_xticklabels(MODELS); a.grid(alpha=0.25)
ax[0, 0].set_ylabel('<2y symptomatic VE (%)'); ax[1, 0].set_ylabel('increment (points)')
h = [plt.Line2D([], [], color=col[s], marker='s', ls='', label=LAB[s]) for s in SRC] + [plt.Line2D([], [], color='k', marker='o', mfc='none', ls='', label='6-mo booster (open)'), plt.Line2D([], [], color='k', marker='s', ls='', label='9-mo booster (filled)')]
fig.legend(handles=h, fontsize=8, loc='lower center', ncol=5); fig.suptitle('Malawi, each fit at its own fitted parameters (course take 0.6, FOI x1, booster take 0.85); one point per seed', fontsize=10)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(HERE / 'figures/fitted_overlay_ve_booster.png', dpi=130); (HERE / 'outputs/overlay_fitted.txt').write_text('\n'.join(lines))
print('\n'.join(l for l in lines if l.startswith('cov 0.664')))
