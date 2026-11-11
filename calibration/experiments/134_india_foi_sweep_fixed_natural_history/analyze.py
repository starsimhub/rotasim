"""Exp 134: VE and booster increment against FOI multiplier with natural history fixed (India, Hasso agebinned / Hasso infnum / cohort TN age_binned)."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
ROLL = {'<2y': [0, 1, 2], '6-23m': [1, 2], '<12m': [0, 1]}
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
REF = {(r['grp'], r['seed'], r['foi'], r['timing']): r for r in RAW if r['kind'] == 'ref'}
def ve(r, ref, oc, k):
    ir, iru, pct = np.array(r[oc]), np.array(ref[oc]), np.array(r['pct']); idx = ROLL[k]; w = pct[idx] / pct[idx].sum()
    return 1 - float(w @ ir[idx]) / float(w @ iru[idx])
def inc_abs(ref, oc='ir_symp', k='<2y'):
    pct = np.array(ref['pct']); idx = ROLL[k]; w = pct[idx] / pct[idx].sum(); return float(w @ np.array(ref[oc])[idx])
BAD = {(r['grp'], r['seed'], r['foi'], r['timing']) for r in RAW if min(min(r['ir_all']), min(r['ir_symp'])) < 0 and r['kind'] == 'ref'}
BADRUN = {(r['grp'], r['seed'], r['foi'], r['timing']) for r in RAW if r['kind'] != 'ref' and not r.get('infeasible') and min(min(r['ir_all']), min(r['ir_symp'])) < 0}
rows = []
for r in RAW:
    if (r['grp'], r['seed'], r['foi'], r['timing']) in BAD | BADRUN: continue
    if r['kind'] != 'boost' or r.get('infeasible'): continue
    ref = REF[(r['grp'], r['seed'], r['foi'], r['timing'])]
    d = dict(grp=r['grp'], seed=r['seed'], foi=r['foi'], timing=r['timing'], T=r['T'], scen=r['scen'], ref_symp=inc_abs(ref))
    for oc in ('ir_all', 'ir_symp'):
        for k in ROLL: d[f'{oc}_{k}'] = 100 * ve(r, ref, oc, k)
    rows.append(d)
print('dropped (ODE negative incidence): ref', sorted(BAD), 'runs', len(BADRUN)); df = pd.DataFrame(rows); df.to_csv(HERE / 'outputs/foi_sweep_ve.csv', index=False)
GRP = {'hasso_shape|agebinned': ('Hasso agebinned', 'C1'), 'hasso_shape|infnum': ('Hasso infnum', 'C3'), 'cohort_tn|age_binned': ('cohort TN age_binned', 'C0')}
oc = 'ir_symp_<2y'; L = []
def piv(g, T, timing, scen, seed=None):
    d = df[(df.grp == g) & np.isclose(df['T'], T) & (df.timing == timing) & (df.scen == scen)]
    if seed is not None: d = d[d.seed == seed]
    return d.groupby('foi')[oc].agg(['mean', 'min', 'max'])
for T in (0.6, 0.5):
    L.append(f'=== take {T}, primary 0.664, <2y symptomatic VE (%), mean [min,max] over seeds')
    for g, (lab, _) in GRP.items():
        no = piv(g, T, '9mo', 'none'); bl9 = piv(g, T, '9mo', 'blind'); bl6 = piv(g, T, '6mo', 'blind'); n6 = piv(g, T, '6mo', 'none')
        L.append(lab)
        for f in no.index: L.append(f"  FOI x{f:<5} none {no.loc[f,'mean']:5.1f} | blind9 {bl9.loc[f,'mean']:5.1f} (+{bl9.loc[f,'mean']-no.loc[f,'mean']:4.1f}) | blind6 {bl6.loc[f,'mean']:5.1f} (+{bl6.loc[f,'mean']-n6.loc[f,'mean']:4.1f})  [ref <2y symp IR {df[(df.grp==g)&(df.foi==f)].ref_symp.mean():.3f}]")
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
df = df[~((df.grp == 'hasso_shape|infnum') & (df.seed == 111) & (df.foi < 0.85))]   # figure only: near-threshold / solver-failure points
fig, ax = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
for r_ in range(2): ax[r_, 1].sharey(ax[r_, 0])
for j, T in enumerate((0.6, 0.5)):
    for g, (lab, c) in GRP.items():
        for k, sd in enumerate(sorted(df[df.grp == g].seed.unique())):
            no = piv(g, T, '9mo', 'none', sd); b9 = piv(g, T, '9mo', 'blind', sd); b6 = piv(g, T, '6mo', 'blind', sd); n6 = piv(g, T, '6mo', 'none', sd); kw = dict(color=c, alpha=0.8 if k == 0 else 0.45, lw=1.3)
            ax[j, 0].plot(no.index, no['mean'], marker='o', ms=3, label=lab if (j == 0 and k == 0) else None, **kw); ax[j, 1].plot(b9.index, b9['mean'], marker='s', ms=3, **kw)
            ax[j, 2].plot(b9.index, b9['mean'] - no['mean'], marker='s', ms=3, **kw); ax[j, 2].plot(b6.index, b6['mean'] - n6['mean'], ls='--', **kw)
for i, T in enumerate((0.6, 0.5)):
    ax[i, 0].set_title(f'No booster, course take {T}', fontsize=9); ax[i, 1].set_title(f'Blind 9-mo booster, take {T}', fontsize=9); ax[i, 2].set_title(f'Blind booster increment: 9 mo solid, 6 mo dashed (take {T})', fontsize=9)
    for a in ax[i]: a.grid(alpha=0.25); a.axvline(1.0, color='k', lw=0.6, ls=':')
    ax[i, 0].set_ylabel('<2y symptomatic VE (%)'); ax[i, 1].set_ylabel('<2y symptomatic VE (%), same axis as left'); ax[i, 2].set_ylabel('increment = middle minus left (points)')
for a in ax[1]: a.set_xlabel('FOI multiplier on fitted base_beta (natural history fixed)')
ax[0, 0].legend(fontsize=8); fig.text(0.5, 0.005, 'Hasso infnum seed 111 omitted below FOI x0.85 in this figure (ODE failure / near-threshold; see SUMMARY obs 6)', ha='center', fontsize=8); fig.suptitle('India, primary coverage 0.664, booster take 0.85: VE against FOI with every other fitted parameter fixed', fontsize=10); plt.tight_layout(); plt.savefig(HERE / 'figures/foi_sweep.png', dpi=130)
