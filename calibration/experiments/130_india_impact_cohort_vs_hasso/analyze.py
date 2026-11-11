"""Exp 130: India impact and booster, cohort-selected age_binned ridges (exp102 TN, Nair) vs Hasso India fits (exp124, four structures)."""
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
rows = []
for r in RAW:
    if r['kind'] == 'ref' or r.get('infeasible'): continue
    ref = REF[(r['grp'], r['seed'], r['foi'], r['timing'])]
    d = dict(kind=r['kind'], grp=r['grp'], seed=r['seed'], timing=r['timing'], cov=r['cov'], T=r['T'], scen=r['scen'], mat=r['mat_mean_d'])
    for oc in ('ir_all', 'ir_symp'):
        for k in ROLL: d[f'{oc}_{k}'] = ve(r, ref, oc, k)
    rows.append(d)
df = pd.DataFrame(rows); df[['src', 'model']] = df.grp.str.split('|', expand=True); df.to_csv(HERE / 'outputs/ve_results.csv', index=False)
GR = ['cohort_tn|age_binned', 'cohort_nair|age_binned', 'hasso_shape|infage', 'hasso_shape|agebinned', 'hasso_shape|infnum', 'hasso_shape|mono']
def mr(s): return 'n/a' if len(s) == 0 else f'{100 * s.median():.1f} [{100 * s.min():.1f}, {100 * s.max():.1f}]'
imp = df[df.kind == 'impact']; b = df[df.kind == 'boost']; L = []
L.append('MATERNAL DURATION (d) and highest feasible swept take (cov 0.85)')
for g in GR:
    s = imp[(imp.grp == g) & np.isclose(imp['cov'], 0.85)]; L.append(f"{g:24s} mat {sorted(s.groupby('seed').mat.first().round(0).astype(int).tolist())}  max take per seed {sorted(s.groupby('seed')['T'].max().round(2).tolist())}")
L += ['', 'NO-BOOSTER <2y SYMPTOMATIC VE (%), 6/10/14 wk; median [min, max] over seeds, at common takes 0.5 and 0.6, coverage 0.664 / 0.85']
for T in (0.5, 0.6):
    for cov in (0.664, 0.85):
        L.append(f'take {T} cov {cov}:')
        for g in GR: L.append(f"   {g:24s} <2y {mr(imp[(imp.grp == g) & np.isclose(imp['T'], T) & np.isclose(imp['cov'], cov)]['ir_symp_<2y'])}   <12m {mr(imp[(imp.grp == g) & np.isclose(imp['T'], T) & np.isclose(imp['cov'], cov)]['ir_symp_<12m'])}   all-infection 6-23m {mr(imp[(imp.grp == g) & np.isclose(imp['T'], T) & np.isclose(imp['cov'], cov)]['ir_all_6-23m'])}")
L += ['', 'COHORT RIDGES AT THEIR OWN FITTED TAKE (per seed 0.67-0.73 TN, 0.82-0.85 Nair): no-booster <2y symptomatic VE, cov 0.85']
for g in GR[:2]:
    v = []
    for seed, s in imp[(imp.grp == g) & np.isclose(imp['cov'], 0.85)].groupby('seed'):
        tmax = s[~s['T'].isin([0.4, 0.5, 0.6, 0.7, 0.8])]['T']
        if len(tmax): v.append(s[np.isclose(s['T'], tmax.iloc[0])]['ir_symp_<2y'].iloc[0])
    L.append(f'   {g:24s} {mr(pd.Series(v))} (n={len(v)} seeds with an off-grid fitted take)')
L += ['', 'BOOSTER, <2y SYMPTOMATIC VE (%): none -> blind (increment); MCV1 0.97; take 0.5 and 0.6; primary coverage 0.85; 6mo / 9mo']
inc = {}
for T in (0.5, 0.6):
    for tm in ('6mo', '9mo'):
        for g in GR:
            bb = b[(b.grp == g) & (b.timing == tm) & np.isclose(b['cov'], 0.85) & np.isclose(b['T'], T)]; no = bb[bb.scen == 'none'].set_index('seed')['ir_symp_<2y']
            row = []
            for sc in ('blind', 'series', 'anydose', 'primcov'):
                v = bb[bb.scen == sc].set_index('seed')['ir_symp_<2y']; inc[(T, tm, g, sc)] = v - no; row.append(f'{sc} +{mr(v - no)}')
            L.append(f'take {T} {tm} {g:24s} none {mr(no)} | ' + ' '.join(row))
L += ['', 'BOOSTER 6-23m ALL-INFECTION increment (points), blind, take 0.6, primary 0.85']
for tm in ('6mo', '9mo'):
    for g in GR:
        bb = b[(b.grp == g) & (b.timing == tm) & np.isclose(b['cov'], 0.85) & np.isclose(b['T'], 0.6)]; no = bb[bb.scen == 'none'].set_index('seed')['ir_all_6-23m']
        L.append(f"{tm} {g:24s} +{mr(bb[bb.scen == 'blind'].set_index('seed')['ir_all_6-23m'] - no)}")
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
lab = ['cohort TN\nage_binned', 'cohort Nair\nage_binned', 'Hasso\ninfage', 'Hasso\nagebinned', 'Hasso\ninfnum', 'Hasso\nmono']; col = ['C0', 'C9', 'C4', 'C1', 'C3', 'C2']
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for i, g in enumerate(GR):
    v = imp[(imp.grp == g) & np.isclose(imp['T'], 0.6) & np.isclose(imp['cov'], 0.85)].groupby('seed')['ir_symp_<2y'].first(); ax[0].scatter([i] * len(v), 100 * v, color=col[i], s=26)
    for tm, mk, off in (('6mo', 'o', -0.1), ('9mo', 's', 0.1)): v = inc[(0.6, tm, g, 'blind')]; ax[2].scatter([i + off] * len(v), 100 * v, color=col[i], marker=mk, s=26, facecolor=col[i] if tm == '9mo' else 'white')
    bb = imp[(imp.grp == g) & np.isclose(imp['cov'], 0.85)]
    for seed, s in bb.groupby('seed'): s = s.sort_values('T'); ax[1].plot(100 * s['T'], 100 * s['ir_symp_<2y'], color=col[i], alpha=0.6, lw=1)
for a, t in zip(ax, ['No-booster <2y symptomatic VE, take 0.6, cov 0.85', 'No-booster VE against course take (cov 0.85)', 'Blind booster increment, take 0.6, primary 0.85 (hollow 6 mo, filled 9 mo)']):
    a.set_title(t, fontsize=9)
ax[0].set_xticks(range(6)); ax[0].set_xticklabels(lab, fontsize=7); ax[2].set_xticks(range(6)); ax[2].set_xticklabels(lab, fontsize=7); ax[0].set_ylabel('VE (%)'); ax[1].set_xlabel('course take (%)'); ax[1].set_ylabel('VE (%)'); ax[2].set_ylabel('points')
plt.tight_layout(); plt.savefig(HERE / 'figures/india_cohort_vs_hasso.png', dpi=130)
