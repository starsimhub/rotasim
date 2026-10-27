"""Exp 104 m-sensitivity analysis: VE and booster increment vs m (ridges fixed, course take held fixed)."""
import json, pathlib
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
BINS = ['<6m', '6-11m', '12-23m', '24-35m', '36m+']; ROLL = {'<2y': [0, 1, 2], '6-23m': [1, 2]}
RAW = [json.loads(l) for l in open(HERE / 'outputs/m_sens_raw.jsonl')]
REF = {(r['site'], r['seed'], r['foi']): r for r in RAW if r['kind'] == 'ref'}
def ve(r, ref, oc, k):
    ir, iru, pct = np.array(r[oc]), np.array(ref[oc]), np.array(r['pct']); idx = ROLL[k]
    w = pct[idx] / pct[idx].sum(); return 1 - float(w @ ir[idx]) / float(w @ iru[idx])
rows = []
for r in RAW:
    if r['kind'] == 'ref': continue
    ref = REF[(r['site'], r['seed'], r['foi'])]
    d = dict(kind=r['kind'], site=r['site'], seed=r['seed'], foi=r['foi'], cov=r['cov'], T=r['T'], btake=r['btake'], m=r['m'], infeasible=bool(r.get('infeasible')))
    if not d['infeasible']:
        for oc in ('ir_symp', 'ir_all'):
            for k in ROLL: d[f'{oc}_{k}'] = ve(r, ref, oc, k)
    rows.append(d)
df = pd.DataFrame(rows); df.to_csv(HERE / 'outputs/m_sens_ve.csv', index=False)
def mr(s): s = s.dropna(); return f'{100*s.median():.0f} [{100*s.min():.0f}, {100*s.max():.0f}]' if len(s) else 'n/a'
L = []
imp = df[df.kind == 'impact']; ms = sorted(df.m.unique())
L.append('MALAWI: infeasible fraction (seeds x cov) by course take and m; and top feasible take')
for m in ms:
    sub = imp[(imp.site == 'malawi') & (imp.m == m) & (imp.foi == 1.0) & np.isclose(imp['cov'], 0.89)]
    ok = sub[~sub.infeasible]
    L.append(f'  m={m}: max feasible take per seed median {ok.groupby("seed")["T"].max().median():.2f}; feasible at 0.8: {int((~sub[np.isclose(sub["T"],0.8)].infeasible).sum())}/6, 0.9: {int((~sub[np.isclose(sub["T"],0.9)].infeasible).sum())}/6, 0.98: {int((~sub[np.isclose(sub["T"],0.98)].infeasible).sum())}/6')
L.append('\nMALAWI <2y symptomatic VE, cov 0.89, FOI x1, take 0.6: median [min,max] by m   (all-infection in second column)')
for m in ms:
    s = imp[(imp.site == 'malawi') & (imp.m == m) & (imp.foi == 1.0) & np.isclose(imp['cov'], 0.89) & np.isclose(imp['T'], 0.6)]
    L.append(f'  m={m}: symp {mr(s["ir_symp_<2y"])}   all {mr(s["ir_all_<2y"])}')
L.append('\nMALAWI best case (cov 0.89, FOI x0.7): max over seeds and feasible takes of <2y symptomatic VE')
for m in ms:
    s = imp[(imp.site == 'malawi') & (imp.m == m) & (imp.foi == 0.7) & np.isclose(imp['cov'], 0.89) & ~imp.infeasible]
    b = s.loc[s['ir_symp_<2y'].idxmax()]
    L.append(f'  m={m}: {100*b["ir_symp_<2y"]:.1f}% at take {b["T"]} (seed {b.seed})')
L.append('\nINDIA 6-23m symptomatic VE at each seed\'s fitted course take, cov 0.664 and 0.85, FOI x1, by m')
for site in ('india_tn', 'india_nair', 'india_chaud'):
    Tfit = {(r['seed']): r['T'] for r in RAW if r['kind'] == 'boost' and r['site'] == site}
    for cov in (0.664, 0.85):
        for m in ms:
            s = imp[(imp.site == site) & (imp.m == m) & (imp.foi == 1.0) & np.isclose(imp['cov'], cov) & ~imp.infeasible]
            s = s[[np.isclose(t, Tfit[sd]) for t, sd in zip(s['T'], s.seed)]] if len(s) else s
            L.append(f'  {site} cov {cov} m={m}: {mr(s["ir_symp_6-23m"])} (n={len(s)})')
L.append('\nINDIA: smallest swept take reaching 75% in 6-23m symptomatic VE (cov 0.85, FOI x1), median over seeds, by m')
for site in ('india_tn', 'india_nair', 'india_chaud'):
    out = []
    for m in ms:
        s = imp[(imp.site == site) & (imp.m == m) & (imp.foi == 1.0) & np.isclose(imp['cov'], 0.85) & ~imp.infeasible & (imp['ir_symp_6-23m'] >= 0.75)]
        t = s.groupby('seed')['T'].min()
        out.append(f'm={m}: {t.median():.2f} ({len(t)}/6 seeds reach)' if len(t) else f'm={m}: none')
    L.append(f'  {site}: ' + '; '.join(out))
L.append('\nBOOSTER increment (booster take 0.85, 6mo, cov 0.664, all-infection, pts), median [min,max], by m')
bo = df[df.kind == 'boost']
for site in ('malawi', 'india_tn', 'india_nair', 'india_chaud'):
    for m in ms:
        a = bo[(bo.site == site) & (bo.m == m) & np.isclose(bo['cov'], 0.664) & ~bo.infeasible]
        b0 = a[a.btake == 0].set_index('seed'); b1 = a[a.btake > 0].set_index('seed')
        for k in ('6-23m', '<2y') if False else ('6-23m',):
            inc = (b1[f'ir_all_{k}'] - b0[f'ir_all_{k}']).dropna(); nb = b0[f'ir_all_{k}']
            L.append(f'  {site} m={m}: no-booster {mr(nb)} -> +booster {mr(b1[f"ir_all_{k}"])}; increment {100*inc.median():.1f} [{100*inc.min():.1f}, {100*inc.max():.1f}] (n={len(inc)})')
(HERE / 'outputs/m_sens_analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for m in ms:   # left: Malawi <2y symptomatic VE vs course take (cov 0.89, FOI x0.7), best seed
    s = imp[(imp.site == 'malawi') & (imp.m == m) & (imp.foi == 0.7) & np.isclose(imp['cov'], 0.89) & ~imp.infeasible]
    g = s.groupby('T')['ir_symp_<2y'].max(); ax[0].plot(g.index, 100 * g.values, 'o-', label=f'm={m}')
ax[0].axhline(75, color='k', ls=':'); ax[0].set(xlabel='course take', ylabel='<2y symptomatic VE, % (max over seeds)', title='Malawi, cov 0.89, FOI x0.7: line ends at feasibility cap'); ax[0].legend()
for site, c in (('india_tn', 'C0'), ('india_nair', 'C1'), ('india_chaud', 'C2')):
    Tfit = {r['seed']: r['T'] for r in RAW if r['kind'] == 'boost' and r['site'] == site}
    v, i = [], []
    for m in ms:
        s = imp[(imp.site == site) & (imp.m == m) & (imp.foi == 1.0) & np.isclose(imp['cov'], 0.664) & ~imp.infeasible]
        s = s[[np.isclose(t, Tfit[sd]) for t, sd in zip(s['T'], s.seed)]]; v.append(100 * s['ir_symp_6-23m'].median())
        a_ = bo[(bo.site == site) & (bo.m == m) & np.isclose(bo['cov'], 0.664)]; b0 = a_[a_.btake == 0].set_index('seed'); b1 = a_[a_.btake > 0].set_index('seed')
        i.append(100 * (b1['ir_all_6-23m'] - b0['ir_all_6-23m']).median())
    ax[1].plot(ms, v, 'o-', color=c, label=site); ax[2].plot(ms, i, 'o-', color=c, label=site)
ax[1].set(xlabel='m', ylabel='6-23m symptomatic VE, % (fitted take, cov 0.664)', title='India VE vs m'); ax[1].legend()
ax[2].set(xlabel='m', ylabel='booster increment, pts (all-infection 6-23m)', title='India booster increment vs m'); ax[2].legend()
plt.tight_layout(); plt.savefig(HERE / 'figures/m_sensitivity.png', dpi=130)
