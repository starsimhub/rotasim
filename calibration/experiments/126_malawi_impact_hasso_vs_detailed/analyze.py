"""Exp 126: Malawi impact and booster (exp117 grid) on exp114 fits (detailed data) vs exp124 fits (pooled Hasso curve), by structure."""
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
    d = dict(kind=r['kind'], grp=r['grp'], seed=r['seed'], foi=r['foi'], timing=r['timing'], cov=r['cov'], T=r['T'], scen=r['scen'], mat=r['mat_mean_d'])
    for oc in ('ir_all', 'ir_symp'):
        for k in ROLL: d[f'{oc}_{k}'] = ve(r, ref, oc, k)
    rows.append(d)
df = pd.DataFrame(rows); df[['src', 'model']] = df.grp.str.split('|', expand=True); df.to_csv(HERE / 'outputs/ve_results.csv', index=False)
SRC = ['detailed_ve', 'detailed_shape', 'hasso_shape']; MODELS = ['infage', 'agebinned', 'infnum', 'mono']
def mr(s): return 'n/a' if len(s) == 0 else f'{100 * s.median():.1f} [{100 * s.min():.1f}, {100 * s.max():.1f}]'
L = []; imp = df[df.kind == 'impact']; b = df[df.kind == 'boost']
L.append('MATERNAL DURATION (d) per fit, and course takes that were feasible (cov 0.89)')
for m in MODELS:
    for s in SRC:
        g = imp[(imp.model == m) & (imp.src == s)]; L.append(f'{m:9s} {s:15s} mat {sorted(g.groupby("seed").mat.first().round(0).astype(int).tolist())}  max feasible take per seed {sorted(g.groupby("seed")["T"].max().round(2).tolist())}')
L += ['', 'NO-BOOSTER <2y SYMPTOMATIC VE (%), take 0.6, FOI x1, 6mo layout; median [min, max] over seeds']
for cov in (0.664, 0.89):
    for m in MODELS:
        L.append(f'cov {cov} {m:9s} ' + '   '.join(f'{s}: {mr(imp[(imp.model == m) & (imp.src == s) & (imp.foi == 1.0) & np.isclose(imp["T"], 0.6) & np.isclose(imp["cov"], cov)]["ir_symp_<2y"])}' for s in SRC))
L += ['', 'BEST CASE <2y SYMPTOMATIC VE (cov 0.89, highest feasible swept take, no booster), FOI x0.7 / x1']
best = {}
for m in MODELS:
    for s in SRC:
        for f in (0.7, 1.0):
            g = imp[(imp.model == m) & (imp.src == s) & (imp.foi == f) & np.isclose(imp['cov'], 0.89)].sort_values('T').groupby('seed').tail(1)
            best[(m, s, f)] = g['ir_symp_<2y']
        L.append(f'{m:9s} {s:15s} x0.7 {mr(best[(m, s, 0.7)])}  x1 {mr(best[(m, s, 1.0)])}')
L += ['', 'BOOSTER, <2y SYMPTOMATIC VE (%), 9mo booster, take 0.6 primary; none -> series / anydose / blind']
inc = {}
for cov in (0.664, 0.89):
    for m in MODELS:
        for s in SRC:
            g = b[(b.model == m) & (b.src == s) & (b.timing == '9mo') & np.isclose(b['cov'], cov)]; no = g[g.scen == 'none'].set_index('seed')['ir_symp_<2y']
            vals = {sc: g[g.scen == sc].set_index('seed')['ir_symp_<2y'] for sc in ('series', 'anydose', 'blind')}
            inc[(cov, m, s)] = {sc: v - no for sc, v in vals.items()}
            L.append(f'primary {cov} {m:9s} {s:15s} none {mr(no)} | ' + ' '.join(f'{sc} {mr(v)} (+{mr(v - no)})' for sc, v in vals.items()))
L += ['', 'BOOSTER, 6-23m ALL-INFECTION VE increment over no booster (points), 9mo, primary 0.664']
for m in MODELS:
    for s in SRC:
        g = b[(b.model == m) & (b.src == s) & (b.timing == '9mo') & np.isclose(b['cov'], 0.664)]; no = g[g.scen == 'none'].set_index('seed')['ir_all_6-23m']
        L.append(f'{m:9s} {s:15s} ' + ' '.join(f'{sc} +{mr(g[g.scen == sc].set_index("seed")["ir_all_6-23m"] - no)}' for sc in ('series', 'anydose', 'blind')))
L += ['', 'BOOSTER RULE ORDER by median <2y symptomatic VE (9mo, primary 0.664) per structure and source']
for m in MODELS:
    for s in SRC:
        g = b[(b.model == m) & (b.src == s) & (b.timing == '9mo') & np.isclose(b['cov'], 0.664)]
        o = g.groupby('scen')['ir_symp_<2y'].median().sort_values(ascending=False); L.append(f'{m:9s} {s:15s} ' + ' > '.join(o.index))
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
col = dict(zip(SRC, ['C0', 'C1', 'C3'])); fig, ax = plt.subplots(1, 3, figsize=(15, 4.4)); x = np.arange(4); off = dict(zip(SRC, [-0.2, 0, 0.2]))
for j, s in enumerate(SRC):
    for i, m in enumerate(MODELS):
        v = imp[(imp.model == m) & (imp.src == s) & (imp.foi == 1.0) & np.isclose(imp['T'], 0.6) & np.isclose(imp['cov'], 0.89)].groupby('seed')['ir_symp_<2y'].first()
        ax[0].scatter([i + off[s]] * len(v), 100 * v, color=col[s], s=22, label=s if i == 0 else None)
        v = best[(m, s, 1.0)]; ax[1].scatter([i + off[s]] * len(v), 100 * v, color=col[s], s=22)
        v = inc[(0.664, m, s)]['blind']; ax[2].scatter([i + off[s]] * len(v), 100 * v, color=col[s], s=22)
for a, t, yl in zip(ax, ['No booster, take 0.6, cov 0.89', 'Best case: highest feasible take, cov 0.89, FOI x1', 'Blind 9-mo booster increment, primary 0.664'], ['<2y symptomatic VE (%)', '<2y symptomatic VE (%)', 'increment (points)']):
    a.set_xticks(x); a.set_xticklabels(MODELS); a.set_title(t, fontsize=9); a.set_ylabel(yl)
ax[1].axhline(75, color='k', ls=':'); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(HERE / 'figures/hasso_vs_detailed_impact.png', dpi=130)
