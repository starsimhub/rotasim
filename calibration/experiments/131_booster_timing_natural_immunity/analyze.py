"""Exp 131: dependence of the booster increment on natural-infection immunity, 6-month vs 9-month booster (exp129's grid)."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = pathlib.Path(__file__).resolve().parent
R = pd.DataFrame([json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')])
if 'infeasible' in R: R = R[R.infeasible.isna()]
E129 = pd.read_csv(HERE.parent / '129_booster_sensitivity_natural_immunity/outputs/oat_results.csv')[['base', 'param', 'value', 'ok']]
R = R.merge(E129, on=['base', 'param', 'value'], how='left')
for c in [c for c in R.columns if c.startswith(('inc_', 've0_'))]: R[c] = 100 * R[c]
R.to_csv(HERE / 'outputs/oat_timing_results.csv', index=False)
PRM = ['sus_after_1', 'sus_r2', 'sus_r3', 'titer_scale', 'T', 'BT']; MODELS = ['infage', 'agebinned', 'infnum', 'mono']; COL = dict(zip(MODELS, ['C0', 'C1', 'C3', 'C2']))
L = ['One-at-a-time grid (exp129), booster at 6 vs 9 months, primary coverage 0.664, MCV1 0.89, booster take 0.85 unless varied.',
     'Range = max - min over the parameter grid (points), median over 8 bases [min, max]; slope = median per-base linear slope (points per unit).']
def rng(s): v = s.groupby('base').agg(lambda x: x.max() - x.min()); return f'{v.median():.1f} [{v.min():.1f}, {v.max():.1f}]'
for oc, lab in (('inc_sym2y', '<2y symptomatic increment'), ('inc_all623', '6-23m all-infection increment')):
    for sc in ('blind', 'series'):
        L += ['', f'{lab}, rule {sc}:']
        for prm in PRM:
            s = R[R.param == prm]
            sl = lambda tm: np.median([np.polyfit(g['value'] if prm != 'titer_scale' else g['mat_mean_d'], g[f'{oc}_{tm}_{sc}'], 1)[0] for _, g in s.groupby('base') if len(g) > 2])
            L.append(f"  {prm:12s} range 6mo {rng(s.set_index('base')[f'{oc}_6mo_{sc}'])}  9mo {rng(s.set_index('base')[f'{oc}_9mo_{sc}'])}   slope 6mo {sl('6mo'):+.1f}  9mo {sl('9mo'):+.1f}")
L += ['', '6mo minus 9mo increment (blind, <2y symptomatic), median over bases, by parameter value:']
for prm in ('sus_after_1', 'sus_r2', 'sus_r3'):
    s = R[R.param == prm].assign(d=lambda x: x['inc_sym2y_6mo_blind'] - x['inc_sym2y_9mo_blind']); L.append(f'  {prm}: ' + ', '.join(f'{v}: {g.d.median():+.1f}' for v, g in s.groupby('value')))
L += ['', 'Base fits (unperturbed value of each parameter near grid): increment 6mo / 9mo at the grid point closest to base T=0.6 (take row) , blind <2y:']
t = R[(R.param == 'T') & np.isclose(R.value, 0.6)]
for _, r in t.iterrows(): L.append(f"  {r.base:24s} 6mo {r['inc_sym2y_6mo_blind']:.1f}  9mo {r['inc_sym2y_9mo_blind']:.1f}  diff {r['inc_sym2y_6mo_blind'] - r['inc_sym2y_9mo_blind']:+.1f}")
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
fig, ax = plt.subplots(2, 4, figsize=(16, 6.6)); PP = ['sus_after_1', 'sus_r2', 'sus_r3', 'BT']
LAB = {'sus_after_1': 'susceptibility after 1 infection', 'sus_r2': 'susceptibility after 2', 'sus_r3': 'susceptibility after 3', 'BT': 'booster take'}
for j, prm in enumerate(PP):
    for bid, g in R[R.param == prm].groupby('base'):
        g = g.sort_values('value'); m = bid.split('|')[1]; ls = '-' if bid.startswith('hasso') else ':'
        ax[0, j].plot(g['value'], g['inc_sym2y_9mo_blind'], color=COL[m], ls=ls, lw=1.2); ax[0, j].plot(g['value'], g['inc_sym2y_6mo_blind'], color=COL[m], ls=ls, lw=0.8, alpha=0.5, marker='o', ms=3)
        ax[1, j].plot(g['value'], g['inc_sym2y_6mo_blind'] - g['inc_sym2y_9mo_blind'], color=COL[m], ls=ls, lw=1.2)
    ax[1, j].axhline(0, color='k', lw=0.6); ax[1, j].set_xlabel(LAB[prm])
ax[0, 0].set_ylabel('blind booster increment (pts)\n<2y symptomatic; line 9 mo, dotted-marker 6 mo'); ax[1, 0].set_ylabel('6-month minus 9-month increment (pts)')
h = [Line2D([], [], color=COL[m], label=m) for m in MODELS] + [Line2D([], [], color='gray', ls='-', label='Hasso + ITS fit'), Line2D([], [], color='gray', ls=':', label='detailed fit')]
ax[0, 3].legend(handles=h, fontsize=7); fig.suptitle('Booster increment against natural-infection immunity, 6- vs 9-month booster (one-at-a-time, 8 base fits, off-fit perturbations)', fontsize=10)
plt.tight_layout(); plt.savefig(HERE / 'figures/booster_timing_sensitivity.png', dpi=130)
