"""Exp 107 analysis: Malawi VE by natural-protection scenario, split by exp101 cluster."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
ROLL = {'<2y': [0, 1, 2], '6-23m': [1, 2]}
CL = {20260817: 'B (weak order-2 protection)', 4: 'B (weak order-2 protection)'}
rows = []
for r in RAW:
    if r.get('infeasible'): continue
    pct = np.array(r['pct'])
    for oc in ('symp', 'all'):
        ir, iru = np.array(r[f'ir_{oc}']), np.array(r[f'ref_ir_{oc}'])
        d = dict(seed=r['seed'], cluster='B' if r['seed'] in CL else 'A', scen=r['scen'], foi=r['foi'], cov=r['cov'], T=r['T'], outcome=oc)
        for k, idx in ROLL.items():
            w = pct[idx] / pct[idx].sum(); d[k] = 1 - float(w @ ir[idx]) / float(w @ iru[idx])
        rows.append(d)
df = pd.DataFrame(rows); df.to_csv(HERE / 'outputs/ve_results.csv', index=False)
def mr(s): return f'{100 * s.median():.0f} [{100 * s.min():.0f}, {100 * s.max():.0f}]'
L = ['Malawi <2y VE (%), median [min,max]; cov 0.89, FOI x1; by scenario, course take, and exp101 cluster (A = 4 take-limited seeds, B = 2 weak-order-2 seeds)', '']
for oc in ('symp', 'all'):
    L.append(f'--- {oc} ---')
    for T in (0.5, 0.6, 0.7, 0.75):
        for cl in ('A', 'B', 'all'):
            s = df[(df.outcome == oc) & (df.foi == 1.0) & np.isclose(df['cov'], 0.89) & np.isclose(df['T'], T) & ((df.cluster == cl) | (cl == 'all'))]
            L.append(f'take {T} cluster {cl:3s}: ' + '  '.join(f'{sc} {mr(s[s.scen == sc]["<2y"])}' for sc in ('orig', 'm2half', 'm2zero', 'susstrong')))
L.append('\nBest case (cov 0.89, FOI x0.7, take 0.75), symptomatic <2y VE, max over seeds / median: ')
for sc in ('orig', 'm2half', 'm2zero', 'susstrong'):
    s = df[(df.outcome == 'symp') & (df.foi == 0.7) & np.isclose(df['cov'], 0.89) & np.isclose(df['T'], 0.75) & (df.scen == sc)]
    L.append(f'  {sc}: max {100 * s["<2y"].max():.0f}, median {100 * s["<2y"].median():.0f}')
L.append('\nVE as a fraction of the course take (symptomatic <2y, cov 0.89, FOI x1, take 0.6): median [min,max]')
for sc in ('orig', 'm2half', 'm2zero', 'susstrong'):
    for cl in ('A', 'B'):
        s = df[(df.outcome == 'symp') & (df.foi == 1.0) & np.isclose(df['cov'], 0.89) & np.isclose(df['T'], 0.6) & (df.scen == sc) & (df.cluster == cl)]
        L.append(f'  {sc:10s} cluster {cl}: ' + mr(s['<2y'] / 0.6))
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True); col = dict(orig='C7', m2half='C1', m2zero='C3', susstrong='C0')
for a, cl in zip(ax, ('A', 'B')):
    for sc in col:
        g = df[(df.outcome == 'symp') & (df.foi == 1.0) & np.isclose(df['cov'], 0.89) & (df.scen == sc) & (df.cluster == cl)].groupby('T')['<2y'].median()
        a.plot(g.index, 100 * g.values, 'o-', color=col[sc], label=sc)
    a.plot([0.5, 0.75], [50, 75], 'k:', lw=1, label='VE = take'); a.set_title(f"cluster {cl}: {'take-limited seeds (order-2 mult ~0)' if cl == 'A' else 'weak order-2 protection seeds (mult ~0.9)'}", fontsize=9)
    a.set_xlabel('course take')
ax[0].set_ylabel('<2y symptomatic VE, % (cov 0.89, FOI x1, no booster)'); ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(HERE / 'figures/natural_protection.png', dpi=130)
