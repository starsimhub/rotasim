"""Exp 106 analysis: history-dependent vs history-blind booster at MCV1 coverage."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
ROLL = {'<2y': [0, 1, 2], '6-23m': [1, 2]}
RAW = [json.loads(l) for g in ('malawi', 'india') for l in open(HERE / f'outputs/raw_{g}.jsonl')]
REF = {(r['site'], r['seed'], r['timing']): r for r in RAW if r['kind'] == 'ref'}
LAB = {'malawi': 'Malawi', 'india_tn': 'India TN', 'india_nair': 'India Nair', 'india_chaud': 'India Chaudhary'}
SC = ['none', 'blind', 'anydose', 'series']
def ve(r, ref, oc, k):
    ir, iru, pct = np.array(r[oc]), np.array(ref[oc]), np.array(r['pct']); idx = ROLL[k]
    w = pct[idx] / pct[idx].sum(); return 1 - float(w @ ir[idx]) / float(w @ iru[idx])
rows = []
for r in RAW:
    if r['kind'] == 'ref' or r.get('infeasible'): continue
    ref = REF[(r['site'], r['seed'], r['timing'])]
    d = dict(site=r['site'], seed=r['seed'], timing=r['timing'], cov=r['cov'], scen=r['scen'], mcv=r['mcv'], c1=r['cond'][0])
    d['boosted'] = {'none': 0.0, 'blind': r['mcv'], 'anydose': r['c1'] * r['mcv'] if 'c1' in r else r['cond'][0] * r['mcv'], 'series': r['cov'] * r['mcv']}[r['scen']]
    for oc in ('ir_all', 'ir_symp'):
        for k in ROLL: d[f'{oc}_{k}'] = ve(r, ref, oc, k)
    rows.append(d)
df = pd.DataFrame(rows); df.to_csv(HERE / 'outputs/ve_results.csv', index=False)
def mr(s, sc=100): return f'{sc * s.median():.1f} [{sc * s.min():.1f}, {sc * s.max():.1f}]'
L = ['6-23m ALL-INFECTION VE (%), median [min,max] over 6 seeds; booster take 0.85; share of ALL children boosted in parentheses', '']
for t in ('9mo', '6mo'):
    for site in LAB:
        for cov in sorted(df[df.site == site]['cov'].unique()):
            b = df[(df.site == site) & (df.timing == t) & np.isclose(df['cov'], cov)]
            L.append(f'{LAB[site]:16s} {t} primary {cov}: ' + '  '.join(f'{s} {mr(b[b.scen == s]["ir_all_6-23m"])} ({100 * b[b.scen == s]["boosted"].median():.0f}%)' for s in SC))
L.append('\nINCREMENT over no booster (pts), 6-23m all-infection, median [min,max]')
for t in ('9mo', '6mo'):
    for site in LAB:
        for cov in sorted(df[df.site == site]['cov'].unique()):
            b = df[(df.site == site) & (df.timing == t) & np.isclose(df['cov'], cov)]; no = b[b.scen == 'none'].set_index('seed')['ir_all_6-23m']
            L.append(f'{LAB[site]:16s} {t} primary {cov}: ' + '  '.join(f'{s} {mr(b[b.scen == s].set_index("seed")["ir_all_6-23m"] - no)}' for s in SC[1:]))
L.append('\nSYMPTOMATIC <2y VE (%), 9mo, median [min,max]')
for site in LAB:
    for cov in sorted(df[df.site == site]['cov'].unique()):
        b = df[(df.site == site) & (df.timing == '9mo') & np.isclose(df['cov'], cov)]
        L.append(f'{LAB[site]:16s} primary {cov}: ' + '  '.join(f'{s} {mr(b[b.scen == s]["ir_symp_<2y"])}' for s in SC))
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
fig, ax = plt.subplots(1, 4, figsize=(15, 4), sharey=True); cols = dict(none='C7', blind='C0', anydose='C1', series='C3')
for a, site in zip(ax, LAB):
    covs = sorted(df[df.site == site]['cov'].unique()); xs = np.arange(len(covs)); w = 0.2
    for j, s in enumerate(SC):
        v = [100 * df[(df.site == site) & (df.timing == '9mo') & np.isclose(df['cov'], c) & (df.scen == s)]['ir_all_6-23m'].median() for c in covs]
        a.bar(xs + (j - 1.5) * w, v, w, color=cols[s], label={'none': 'no booster', 'blind': 'blind (exp105)', 'anydose': 'any primary dose', 'series': 'full series only'}[s])
    a.set_xticks(xs); a.set_xticklabels([f'primary {c}' for c in covs]); a.set_title(f'{LAB[site]} (MCV1 {df[df.site == site].mcv.iloc[0]:.2f})')
ax[0].set_ylabel('6-23m all-infection VE, % (9mo, take 0.85)'); ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(HERE / 'figures/booster_history.png', dpi=130)
