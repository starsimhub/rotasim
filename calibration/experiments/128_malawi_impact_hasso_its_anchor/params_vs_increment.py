"""Exp 128 add-on: fitted natural-immunity parameters vs no-booster VE and blind-booster increment, across the 28 Malawi fits (exp114 ve, exp124 shape, exp127 its)."""
import json, pathlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EX = HERE.parent
MODELS = ['infage', 'agebinned', 'infnum', 'mono']; rows = []
for src, path in (('detailed_ve', EX / '114_malawi_model_comparison_wide_beta/outputs/fits_{m}_ve.jsonl'), ('hasso_shape', EX / '124_hasso_hospital_age_by_site/outputs/fits_malawi_{m}_shape.jsonl'), ('hasso_its', EX / '127_malawi_hasso_its_anchor/outputs/fits_malawi_{m}_its.jsonl')):
    for m in MODELS:
        for l in open(str(path).format(m=m)):
            r = json.loads(l); bp = r['best_params']; om = r['order_mult']
            rows.append(dict(src=src, model=m, seed=r['seed'], sus1=bp['sus_after_1'], sus2=bp['sus_r2'], sus3=bp['sus_r3'], mat_eff=bp.get('maternal_efficacy', np.nan), mat_d=r['mat_mean_d'], beta=np.exp(bp['log_base_beta']), titer=bp.get('log_titer_median', np.nan), symp2=om[1], symp3=om[2]))
P = pd.DataFrame(rows); V = pd.read_csv(HERE / 'outputs/ve_results_all.csv'); V = V[(V.kind == 'boost') & (V.foi == 1.0) & np.isclose(V['T'], 0.6) & np.isclose(V['cov'], 0.664)]
o = []
for (src, m, sd), g in V.groupby(['src', 'model', 'seed']):
    d = dict(src=src, model=m, seed=sd)
    for t in ('6mo', '9mo'):
        gt = g[g.timing == t].set_index('scen')['ir_symp_<2y']; d[f'none_{t}'] = 100 * gt['none']; d[f'inc_{t}'] = 100 * (gt['blind'] - gt['none'])
    o.append(d)
D = P.merge(pd.DataFrame(o), on=['src', 'model', 'seed']); D.to_csv(HERE / 'outputs/params_vs_increment.csv', index=False)
PAR = ['sus1', 'sus2', 'sus3', 'mat_eff', 'mat_d', 'beta', 'titer', 'symp2', 'symp3']; OUT = ['none_9mo', 'inc_9mo', 'inc_6mo']; L = [f'n fits = {len(D)}', '']
L.append('SPEARMAN rho (p) of fitted parameter vs outcome, pooled over all fits | within structure (n per structure shown)')
for oc in OUT:
    L.append(f'--- outcome {oc}')
    for p in PAR:
        s = D[[p, oc]].dropna(); r, pv = spearmanr(s[p], s[oc]); w = []
        for m in MODELS:
            g = D[D.model == m][[p, oc]].dropna()
            w.append(f'{m} {spearmanr(g[p], g[oc])[0]:+.2f}' if g[p].nunique() > 2 else f'{m} n/a')
        L.append(f'  {p:8s} pooled {r:+.2f} (p={pv:.3f}, n={len(s)}) | ' + ', '.join(w))
L += ['', 'FITTED PARAMETERS AND OUTCOMES (medians per structure x source)']
L.append(D.groupby(['model', 'src'])[PAR + OUT].median().round(2).to_string())
L += ['', 'WITHIN-STRUCTURE RANGE of increment (9mo) and of parameters (min-max)']
for m in MODELS:
    g = D[D.model == m]; L.append(f"{m:9s} inc_9mo {g.inc_9mo.min():.1f}-{g.inc_9mo.max():.1f}; " + '; '.join(f'{p} {g[p].min():.2f}-{g[p].max():.2f}' for p in ('sus1', 'sus2', 'sus3', 'mat_d')))
(HERE / 'outputs/params_vs_increment.txt').write_text('\n'.join(L)); print('\n'.join(L))
fig, ax = plt.subplots(2, 4, figsize=(15, 7)); col = dict(zip(MODELS, ['C0', 'C1', 'C3', 'C2'])); mk = {'detailed_ve': 'o', 'hasso_shape': 's', 'hasso_its': '^'}
for j, p in enumerate(['sus1', 'sus2', 'sus3', 'mat_d']):
    for i, oc in enumerate(['inc_9mo', 'none_9mo']):
        for (m, s), g in D.groupby(['model', 'src']): ax[i, j].scatter(g[p], g[oc], color=col[m], marker=mk[s], s=30, label=f'{m}/{s}' if (i == 0 and j == 0) else None)
        ax[i, j].set_xlabel({'sus1': 'sus_after_1', 'sus2': 'sus_r2', 'sus3': 'sus_r3', 'mat_d': 'maternal duration (d)'}[p]); ax[i, j].set_ylabel({'inc_9mo': 'blind 9-mo increment (pts)', 'none_9mo': 'no-booster <2y VE (%)'}[oc]); ax[i, j].grid(alpha=0.25)
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='lower center', ncol=6, fontsize=7); fig.suptitle('Malawi fits (coverage 0.664, take 0.6): outcomes against fitted natural-immunity parameters; colour = structure, marker = fit source', fontsize=10)
plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.savefig(HERE / 'figures/params_vs_increment.png', dpi=130)
