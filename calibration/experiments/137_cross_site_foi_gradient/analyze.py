"""Exp 137: <2 y symptomatic VE (no booster, blind 9-month booster) against median age of first infection at primary coverage 0.85, course take 0.7, for Bangladesh, India and Malawi. India from exp135, Bangladesh and Malawi from this experiment's runs."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
OC = 'ir_symp_<2y'; IDX = [0, 1, 2]
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
REF = {(r['site'], r['grp'], r['seed'], r['foi']): r for r in RAW if r['kind'] == 'ref'}
neg = lambda r: min(min(r['ir_all']), min(r['ir_symp'])) < 0
rows = []
for r in RAW:
    if r['kind'] != 'boost' or r.get('infeasible'): continue
    ref = REF[(r['site'], r['grp'], r['seed'], r['foi'])]
    if neg(r) or neg(ref): continue
    ir, iru, pct = np.array(r['ir_symp']), np.array(ref['ir_symp']), np.array(r['pct']); w = pct[IDX] / pct[IDX].sum()
    rows.append(dict(site=r['site'], grp=r['grp'], seed=r['seed'], foi=r['foi'], scen=r['scen'], med_first=ref['med_first'], ve=100 * (1 - float(w @ ir[IDX]) / float(w @ iru[IDX]))))
new = pd.DataFrame(rows)
ind = pd.read_csv(EXPS / '135_india_median_age_sweep/outputs/median_age_sweep_ve.csv')
ind = ind[np.isclose(ind['cov'], 0.85) & np.isclose(ind['T'], 0.7) & (ind.timing == '9mo') & ind.scen.isin(['none', 'blind'])]
ind = ind[~((ind.grp == 'hasso_shape|infnum') & (ind.seed == 111) & (ind.foi < 0.85))]  # ODE failure / near threshold, as in exp135
ind = pd.DataFrame(dict(site='india', grp=ind.grp, seed=ind.seed, foi=ind.foi, scen=ind.scen, med_first=ind.med_first, ve=ind[OC]))
df = pd.concat([new, ind]); df.to_csv(HERE / 'outputs/cross_site_ve.csv', index=False)
LAB = {'cohort_bd|age_binned': ('cohort age_binned', 'C0'), 'cohort_bd|infnum': ('cohort infnum', 'C2'), 'hasso_shape|agebinned': ('Hasso agebinned', 'C1'), 'hasso_shape|infnum': ('Hasso infnum', 'C3'),
       'cohort_tn|age_binned': ('cohort TN age_binned', 'C0'), 'infnum+age r2=0.75': ('infnum+age r2=0.75', 'C2'), 'infnum+age r2=1.0': ('infnum+age r2=1.0', 'C4'),
       'hasso_its|agebinned': ('Hasso+ITS agebinned', 'C1'), 'hasso_its|infnum': ('Hasso+ITS infnum', 'C3')}
SITE = [('bangladesh', 'Bangladesh (MCV1 0.96)'), ('india', 'India (MCV1 0.97)'), ('malawi', 'Malawi (MCV1 0.89)')]
fig, ax = plt.subplots(3, 2, figsize=(11, 12), sharex=True, sharey=True)
L = ['VE (<2 y symptomatic, %) at primary coverage 0.85, course take 0.7; fit x1 median age of first infection (9-month layout) / VE none / VE blind 9 mo / increment', '']
for i, (s, st) in enumerate(SITE):
    d = df[df.site == s]; seen = set()
    for g, (lab, c) in LAB.items():
        for k, sd in enumerate(sorted(d[d.grp == g].seed.unique())):
            q = d[(d.grp == g) & (d.seed == sd)]
            for j, sc in enumerate(('none', 'blind')):
                z = q[q.scen == sc].sort_values('foi')
                ax[i, j].plot(z.med_first, z.ve, marker='o' if sc == 'none' else 's', ms=3, color=c, lw=1.3, alpha=0.85 if k == 0 else 0.5, label=lab if (j == 0 and lab not in seen) else None)
            seen.add(lab)
            z1 = q[(q.foi == 1.0)]
            if len(z1) == 2 and np.isfinite(z1.med_first.iloc[0]):
                x1 = z1.med_first.iloc[0]
                for j in (0, 1): ax[i, j].axvline(x1, color=c, ls='--', lw=1.0, alpha=0.7)
                v0 = z1[z1.scen == 'none'].ve.iloc[0]; v1 = z1[z1.scen == 'blind'].ve.iloc[0]
                L.append(f'{s} | {lab} seed {sd}: {x1:.1f} m / {v0:.1f} / {v1:.1f} / +{v1 - v0:.1f}')
    ax[i, 0].set_ylabel(f'{st}\n<2y symptomatic VE (%)'); ax[i, 0].legend(fontsize=7, loc='lower right')
    ax[i, 0].set_title('No booster' if i == 0 else '', fontsize=10); ax[i, 1].set_title('Blind 9-month booster (take 0.85)' if i == 0 else '', fontsize=10)
    for a in ax[i]: a.grid(alpha=0.25)
for a in ax[-1]: a.set_xlabel('median age of first infection in the unvaccinated model (months)')
fig.suptitle('Predicted VE against the force-of-infection gradient (median age of first infection), primary coverage 0.85, course take 0.7', fontsize=10)
fig.text(0.5, 0.004, 'Each point is one FOI multiplier (x0.25 to x4; Malawi also x0.05, x0.07, x0.1) with natural history fixed;\nvertical dashed lines = each fit own median age of first infection (FOI x1). Hasso Bangladesh fits omitted except infnum seed 111: they cannot reach take 0.7.', ha='center', fontsize=7)
plt.tight_layout(rect=(0, 0.035, 1, 0.97)); plt.savefig(HERE / 'figures/cross_site_foi_gradient.png', dpi=130)
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
