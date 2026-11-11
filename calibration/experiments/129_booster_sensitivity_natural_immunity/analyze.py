"""Exp 129: associations across the 28 existing Malawi ridges (exp114, 124, 127) and one-at-a-time sensitivity on 8 base fits."""
import os, sys, json, pathlib
os.environ['HASSO_COUNTRY'] = 'malawi'
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; sys.path.insert(0, str(HERE))
import run as RUN
import run_one_seed_uk as B
MODELS = ['infage', 'agebinned', 'infnum', 'mono']; COL = dict(zip(MODELS, ['C0', 'C1', 'C3', 'C2'])); MK = {'detailed_ve': 'o', 'hasso_shape': 's', 'hasso_its': '^'}
L = []
# ---- part 1: associations across existing ridges
d = pd.read_csv(EXPS / '128_malawi_impact_hasso_its_anchor/outputs/ve_results_all.csv'); P = {}
for src, path in (('detailed_ve', EXPS / '114_malawi_model_comparison_wide_beta/outputs/fits_{m}_ve.jsonl'), ('hasso_shape', EXPS / '124_hasso_hospital_age_by_site/outputs/fits_malawi_{m}_shape.jsonl'), ('hasso_its', EXPS / '127_malawi_hasso_its_anchor/outputs/fits_malawi_{m}_its.jsonl')):
    for m in MODELS:
        for l in open(str(path).format(m=m)):
            r = json.loads(l); bp = r['best_params']; P[(f'{src}|{m}', r['seed'])] = dict(src=src, model=m, sus_after_1=bp['sus_after_1'], sus_r2=bp['sus_r2'], sus_r3=bp['sus_r3'], mat=r['mat_mean_d'], mat_eff=bp['maternal_efficacy'])
rows = []
for (grp, seed), p in P.items():
    g = d[(d.grp == grp) & (d.seed == seed)]
    ve0 = g[(g.kind == 'impact') & (g.foi == 1.0) & np.isclose(g['cov'], 0.89) & np.isclose(g['T'], 0.6)]['ir_symp_<2y'].iloc[0]
    b = g[(g.kind == 'boost') & (g.timing == '9mo') & np.isclose(g['cov'], 0.664)]
    rows.append(dict(**p, seed=seed, ve0=100 * ve0, inc=100 * (b[b.scen == 'blind']['ir_symp_<2y'].iloc[0] - b[b.scen == 'none']['ir_symp_<2y'].iloc[0])))
A = pd.DataFrame(rows); A.to_csv(HERE / 'outputs/ridge_associations.csv', index=False)
XS = [('sus_after_1', 'susceptibility after 1 infection'), ('sus_r3', 'susceptibility after 3 infections'), ('mat', 'maternal protection (d)'), ('mat_eff', 'maternal efficacy')]
L.append(f'PART 1: Spearman correlations across {len(A)} existing ridges ({A.groupby(["src", "model"]).ngroups} distinct structure x source combinations); structure-confounded')
for yk, yl in (('inc', 'blind 9-mo booster increment, <2y symptomatic (pts), primary 0.664'), ('ve0', 'no-booster <2y symptomatic VE (%), cov 0.89, take 0.6')):
    L.append(f'  {yl}: ' + ', '.join(f'{xk} rho {spearmanr(A[xk], A[yk])[0]:+.2f}' for xk, _ in XS) + f'   (range {A[yk].min():.1f} to {A[yk].max():.1f})')
fig, ax = plt.subplots(2, 4, figsize=(15, 6.6), sharey='row')
for i, (yk, yl) in enumerate((('inc', 'booster increment (pts)\n<2y symptomatic, blind 9 mo'), ('ve0', 'no-booster <2y\nsymptomatic VE (%)'))):
    for j, (xk, xl) in enumerate(XS):
        a = ax[i, j]
        for (src, m), g in A.groupby(['src', 'model']): a.scatter(g[xk], g[yk], color=COL[m], marker=MK[src], s=34, alpha=0.85)
        a.set_title(f'rho = {spearmanr(A[xk], A[yk])[0]:+.2f}', fontsize=9, loc='right')
        if i == 1: a.set_xlabel(xl)
        if j == 0: a.set_ylabel(yl)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=COL[m], marker='o', ls='', label=m) for m in MODELS] + [Line2D([], [], color='gray', marker=MK[s], ls='', label=s) for s in MK]
ax[0, 3].legend(handles=h, fontsize=7, loc='best'); fig.suptitle(f'Associations across {len(A)} fitted Malawi ridges (exp114, 124, 127; structure-confounded)', fontsize=10)
plt.tight_layout(); plt.savefig(HERE / 'figures/ridge_associations.png', dpi=130); plt.close()
# ---- part 2: one-at-a-time sensitivity
R = pd.DataFrame([json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]); R = R[~R.get('infeasible', pd.Series(False, index=R.index)).fillna(False).astype(bool)] if 'infeasible' in R else R
bases = RUN.load_bases(); base_shape = {}
for bid, b in bases.items():
    names, _ = B.names_bounds(b['model']); base_shape[bid] = float(B.composite_logL(np.array([b['bp'][k] for k in names], float), 'shape', b['model'], RUN.M)[0])
R['dshape'] = R.apply(lambda r: r['shape_logL'] - base_shape[r['base']] if pd.notna(r.get('shape_logL')) else 0.0, axis=1)
R['ok'] = R.dshape > -3.0
for c in ('ve0_2y', 've0_12m', 'inc_sym2y_0.664', 'inc_all623_0.664', 'inc_sym2y_0.89', 'inc_all623_0.89'): R[c] = 100 * R[c]
R.to_csv(HERE / 'outputs/oat_results.csv', index=False)
L += ['', 'PART 2: one-at-a-time sensitivity on 8 base fits (hasso_its seed 211, detailed_ve seed 31). Range = max - min over the parameter grid, median over bases [min, max over bases].',
      'Natural-history parameters are also screened against the Hasso Malawi curve: "compatible" = shape logL within 3 of the unperturbed base.']
for prm, g in RUN.GRIDS.items():
    s = R[R.param == prm]
    def rng(col, sub): 
        v = sub.groupby('base')[col].agg(lambda x: x.max() - x.min()); return f'{v.median():.1f} [{v.min():.1f}, {v.max():.1f}]'
    ok = s[s.ok]; nk = ok.groupby('base').size()
    L.append(f"{prm:12s} grid {g}: VE-level range all {rng('ve0_2y', s)} | booster-increment range all {rng('inc_sym2y_0.664', s)}   || compatible only (n settings per base {int(nk.min())}-{int(nk.max())}): level {rng('ve0_2y', ok)} | increment {rng('inc_sym2y_0.664', ok)}")
L += ['', 'BASE shape logL (Hasso Malawi curve): ' + ', '.join(f'{k} {v:.1f}' for k, v in base_shape.items())]
L += ['', 'Direction (median over bases of slope per unit, sym <2y increment at 0.664 and no-booster VE level):']
for prm in RUN.GRIDS:
    s = R[R.param == prm]; sl = lambda col: np.median([np.polyfit(g['value'] if prm != 'titer_scale' else g['mat_mean_d'], g[col], 1)[0] for _, g in s.groupby('base') if len(g) > 2])
    L.append(f"  {prm:12s} level slope {sl('ve0_2y'):+.2f} pts per unit, increment slope {sl('inc_sym2y_0.664'):+.2f} pts per unit" + (' (unit = 1 day of maternal protection)' if prm == 'titer_scale' else ''))
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
LAB = {'sus_after_1': 'susceptibility after 1 infection', 'sus_r2': 'susceptibility after 2', 'sus_r3': 'susceptibility after 3', 'titer_scale': 'maternal protection (d)', 'T': 'primary course take', 'BT': 'booster take'}
fig, ax = plt.subplots(2, 6, figsize=(19, 6.6), sharey='row')
for j, prm in enumerate(RUN.GRIDS):
    for i, (yc, yl) in enumerate((('ve0_2y', 'no-booster <2y\nsymptomatic VE (%)'), ('inc_sym2y_0.664', 'booster increment (pts)\n<2y symptomatic, blind 9 mo'))):
        a = ax[i, j]
        for bid, g in R[R.param == prm].groupby('base'):
            g = g.sort_values('value'); x = g['mat_mean_d'] if prm == 'titer_scale' else g['value']; m = bid.split('|')[1]
            a.plot(x, g[yc], color=COL[m], ls='-' if bid.startswith('hasso') else '--', lw=1.2, alpha=0.8)
            bad = ~g.ok; a.scatter(x[bad], g[yc][bad], color='white', edgecolor=COL[m], s=26, zorder=3); a.scatter(x[~bad], g[yc][~bad], color=COL[m], s=14, zorder=3)
        if i == 1: a.set_xlabel(LAB[prm])
        if j == 0: a.set_ylabel(yl)
h = [Line2D([], [], color=COL[m], label=m) for m in MODELS] + [Line2D([], [], color='gray', ls='-', label='Hasso + ITS fit'), Line2D([], [], color='gray', ls='--', label='detailed fit'), Line2D([], [], color='gray', marker='o', mfc='white', ls='', label='hollow: case-age fit worse by >3 logL')]
ax[0, 5].legend(handles=h, fontsize=7); fig.suptitle('One-at-a-time sensitivity on 8 fitted Malawi models (all other parameters fixed)', fontsize=10)
plt.tight_layout(); plt.savefig(HERE / 'figures/oat_sensitivity.png', dpi=130)
