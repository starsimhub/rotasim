"""Exp 105 analysis: booster at MCV1 coverage vs no booster and vs booster at primary coverage (exp103 raw results)."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E103 = HERE.parent / '103_population_impact_booster_maternal_ridges'
BINS = ['<6m', '6-11m', '12-23m', '24-35m', '36m+']; ROLL = {'<2y': [0, 1, 2], '6-23m': [1, 2], 'ALL': [0, 1, 2, 3, 4]}
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
REF = {(r['site'], r['seed'], r['timing']): r for r in RAW if r['kind'] == 'ref'}
LAB = {'malawi': 'Malawi', 'india_tn': 'India TN', 'india_nair': 'India Nair', 'india_chaud': 'India Chaudhary'}
MCV = json.load(open(HERE / 'outputs/mcv1_used.json'))['mcv1']
def ve(r, ref, oc, k):
    ir, iru, pct = np.array(r[oc]), np.array(ref[oc]), np.array(r['pct']); idx = ROLL[k]
    w = pct[idx] / pct[idx].sum(); return 1 - float(w @ ir[idx]) / float(w @ iru[idx])
rows = []
for r in RAW:
    if r['kind'] == 'ref' or r.get('infeasible'): continue
    ref = REF[(r['site'], r['seed'], r['timing'])]
    d = dict(site=r['site'], seed=r['seed'], timing=r['timing'], cov=r['cov'], btake=r['btake'], bcov=r['bcov'])
    for oc in ('ir_all', 'ir_symp'):
        for k in ROLL: d[f'{oc}_{k}'] = ve(r, ref, oc, k)
    rows.append(d)
df = pd.DataFrame(rows)
# booster at primary coverage (exp103 grid, FOI x1): same site/seed/timing/cov/btake, T = fitted/0.6
R3 = [json.loads(l) for l in open(E103 / 'outputs/raw_results.jsonl')]
R3ref = {(r['site'], r['seed'], r['foi'], r['timing']): r for r in R3 if r['kind'] == 'ref'}
p3 = {}
for r in R3:
    if r['kind'] == 'boost' and r['btake'] > 0 and not r.get('infeasible') and r['foi'] == 1.0:
        p3[(r['site'], r['seed'], r['timing'], r['cov'], r['btake'])] = {oc: {k: ve(r, R3ref[(r['site'], r['seed'], 1.0, r['timing'])], oc, k) for k in ROLL} for oc in ('ir_all', 'ir_symp')}
def mr(s, sc=100): return f'{sc * s.median():.1f} [{sc * s.min():.1f}, {sc * s.max():.1f}]'
L = [f"MCV1 {json.load(open(HERE / 'outputs/mcv1_used.json'))['year']} used as booster coverage: " + ', '.join(f'{LAB[k]} {v:.2f}' for k, v in MCV.items()), '']
L.append('6-23m ALL-INFECTION VE (%), median [min, max] over 6 seeds; 9mo booster coverage = MCV1; take 0.85')
out = []
for site in LAB:
    for t in ('9mo', '6mo'):
        for cov in sorted(df[df.site == site]['cov'].unique()):
            b = df[(df.site == site) & (df.timing == t) & np.isclose(df['cov'], cov)]
            no = b[b.btake == 0].set_index('seed'); bo = b[np.isclose(b.btake, 0.85)].set_index('seed')
            same = pd.Series({s: p3[(site, s, t, cov, 0.85)]['ir_all']['6-23m'] for s in bo.index if (site, s, t, cov, 0.85) in p3})
            inc = bo['ir_all_6-23m'] - no['ir_all_6-23m']
            L.append(f'{LAB[site]:16s} {t} primary cov {cov}: no booster {mr(no["ir_all_6-23m"])}  +booster@MCV1({MCV[site]:.2f}) {mr(bo["ir_all_6-23m"])}  increment {mr(inc)}  | booster@primary cov (exp103) {mr(same)}')
            out.append((site, t, cov, 100 * no['ir_all_6-23m'].median(), 100 * bo['ir_all_6-23m'].median(), 100 * same.median() if len(same) else np.nan))
L.append('\nBOOSTER-TAKE RANGE at MCV1 coverage, 9mo, 6-23m all-infection increment (pts), median [min,max]')
for site in LAB:
    for cov in sorted(df[df.site == site]['cov'].unique()):
        b = df[(df.site == site) & (df.timing == '9mo') & np.isclose(df['cov'], cov)]; no = b[b.btake == 0].set_index('seed')['ir_all_6-23m']
        L.append(f'{LAB[site]:16s} cov {cov}: ' + '  '.join(f'take {bt}: {mr(b[np.isclose(b.btake, bt)].set_index("seed")["ir_all_6-23m"] - no)}' for bt in (0.75, 0.85, 0.95)))
L.append('\nSYMPTOMATIC <2y VE (%), 9mo, take 0.85, median [min,max]: no booster -> booster@MCV1')
for site in LAB:
    for cov in sorted(df[df.site == site]['cov'].unique()):
        b = df[(df.site == site) & (df.timing == '9mo') & np.isclose(df['cov'], cov)]
        L.append(f'{LAB[site]:16s} cov {cov}: {mr(b[b.btake == 0]["ir_symp_<2y"])} -> {mr(b[np.isclose(b.btake, 0.85)]["ir_symp_<2y"])}')
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); df.to_csv(HERE / 'outputs/ve_results.csv', index=False); print('\n'.join(L))
fig, ax = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
for a, site in zip(ax, LAB):
    o = [x for x in out if x[0] == site and x[1] == '9mo']; xs = np.arange(len(o)); w = 0.27
    a.bar(xs - w, [x[3] for x in o], w, label='no booster'); a.bar(xs, [x[5] for x in o], w, label='booster @ primary cov'); a.bar(xs + w, [x[4] for x in o], w, label='booster @ MCV1')
    a.set_xticks(xs); a.set_xticklabels([f'primary {x[2]}' for x in o]); a.set_title(f'{LAB[site]} (MCV1 {MCV[site]:.2f})')
ax[0].set_ylabel('6-23m all-infection VE, % (9mo, take 0.85)'); ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(HERE / 'figures/booster_mcv1.png', dpi=130)
# Two-panel version (Malawi vs India TN) with the take stated in the labels; the four-panel figure above is kept
PTAKE = {'malawi': 'primary course take 0.6', 'india_tn': 'primary course take fitted per seed'}
fig, ax = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
for a, site in zip(ax, ('malawi', 'india_tn')):
    o = [x for x in out if x[0] == site and x[1] == '9mo']; xs = np.arange(len(o)); w = 0.27
    a.bar(xs - w, [x[3] for x in o], w, label='no booster'); a.bar(xs, [x[5] for x in o], w, label='booster @ primary cov'); a.bar(xs + w, [x[4] for x in o], w, label='booster @ MCV1')
    a.set_xticks(xs); a.set_xticklabels([f'primary coverage {x[2]}' for x in o]); a.set_title(f'{LAB[site]} (MCV1 {MCV[site]:.2f})\n{PTAKE[site]}', fontsize=10)
ax[0].set_ylabel('6-23m all-infection VE, %\n(9-month booster, booster take 0.85)'); ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(HERE / 'figures/booster_mcv1_malawi_vs_india_tn.png', dpi=130)
