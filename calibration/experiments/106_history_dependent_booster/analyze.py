"""Exp 106 analysis: history-dependent vs history-blind booster at MCV1 coverage."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
ROLL = {'<2y': [0, 1, 2], '6-23m': [1, 2], '<12m': [0, 1]}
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
fig, axes = plt.subplots(2, 4, figsize=(15, 7.5), sharey=True); cols = dict(none='C7', blind='C0', anydose='C1', series='C3')
names = {'none': 'no booster', 'blind': 'blind (exp105)', 'anydose': 'any primary dose', 'series': 'full series only'}
for row, timing in zip(axes, ('6mo', '9mo')):
    for a, site in zip(row, LAB):
        covs = sorted(df[df.site == site]['cov'].unique()); xs = np.arange(len(covs)); w = 0.2
        for j, s in enumerate(SC):
            v = [100 * df[(df.site == site) & (df.timing == timing) & np.isclose(df['cov'], c) & (df.scen == s)]['ir_all_6-23m'].median() for c in covs]
            a.bar(xs + (j - 1.5) * w, v, w, color=cols[s], label=names[s])
        a.set_xticks(xs); a.set_xticklabels([f'primary {c}' for c in covs])
        a.set_title(f'{LAB[site]} (MCV1 {df[df.site == site].mcv.iloc[0]:.2f}), {timing} booster', fontsize=10)
    row[0].set_ylabel('6-23m all-infection VE, % (take 0.85)')
axes[0, 0].legend(fontsize=7); plt.tight_layout(); plt.savefig(HERE / 'figures/booster_history.png', dpi=130)

# ---------- no-booster VE vs the data anchors (symptomatic, anchor window) ----------
# data: (point, lo, hi, window). Malawi: Madhi 49.4% +- 1.96*0.125 (fit sigma), window 70 d-12 m, approximated here by the <12m bins (includes the first 10 wk);
# India TN 0.355 [0.281, 0.422] and Nair 0.54 +- 1.96*0.054, 6-24 m (6-23m bins); Chaudhary 2026 complete series 6-23m 46% (22-63).
DATA = {'malawi': (0.494, 0.494 - 1.96 * 0.125, 0.494 + 1.96 * 0.125, '<12m'), 'india_tn': (0.355, 0.281, 0.422, '6-23m'),
        'india_nair': (0.54, 0.54 - 1.96 * 0.054, 0.54 + 1.96 * 0.054, '6-23m'), 'india_chaud': (0.46, 0.22, 0.63, '6-23m')}
L2 = ['NO-BOOSTER symptomatic VE in the anchor window, model median [min,max] over 6 seeds vs data point (95% CI); 9mo layout (identical to 6mo without a booster)']
for site, (pt, lo, hi, win) in DATA.items():
    for cov in sorted(df[df.site == site]['cov'].unique()):
        b = df[(df.site == site) & (df.timing == '9mo') & np.isclose(df['cov'], cov) & (df.scen == 'none')][f'ir_symp_{win}']
        L2.append(f'{LAB[site]:16s} window {win:6s} primary {cov}: model {mr(b)}  data {100 * pt:.1f} ({100 * lo:.1f}, {100 * hi:.1f})  seeds inside CI {int(((b >= lo) & (b <= hi)).sum())}/{len(b)}')
(HERE / 'outputs/vs_data.txt').write_text('\n'.join(L2)); print('\n'.join(L2))
fig, axes = plt.subplots(2, 4, figsize=(15, 7.5), sharey=True)
for row, timing in zip(axes, ('6mo', '9mo')):
    for a, site in zip(row, LAB):
        pt, lo, hi, win = DATA[site]
        covs = sorted(df[df.site == site]['cov'].unique()); xs = np.arange(len(covs)); w = 0.2
        for j, s in enumerate(SC):
            v = [100 * df[(df.site == site) & (df.timing == timing) & np.isclose(df['cov'], c) & (df.scen == s)][f'ir_symp_{win}'].median() for c in covs]
            a.bar(xs + (j - 1.5) * w, v, w, color=cols[s], label=names[s])
        for x in xs:   # same data marker for each primary-coverage group (data come from programmes at their own coverage)
            a.errorbar(x - 2 * w - 0.02, 100 * pt, yerr=[[100 * (pt - lo)], [100 * (hi - pt)]], fmt='D', color='k', ms=5, capsize=3, label='data, point (95% CI)' if x == 0 else None, zorder=5)
        a.set_xticks(xs); a.set_xticklabels([f'primary {c}' for c in covs])
        a.set_title(f'{LAB[site]}, {timing} booster; VE window {win}', fontsize=10)
    row[0].set_ylabel('symptomatic VE, % (take 0.85)')
h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=5, fontsize=9); plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(HERE / 'figures/booster_history_vs_data.png', dpi=130)
