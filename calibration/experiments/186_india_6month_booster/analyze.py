"""Exp 186 analysis: 2036 under-2 VE per posterior draw, 6-month against 9-month booster, by decline scenario. 9-month fast/slow/none come from exp181 raw_post_flat.jsonl, mid from outputs/raw_9mo.jsonl. Writes outputs/summary_6v9.txt, outputs/ve_by_draw.csv, figures/six_vs_nine.png."""
import json, pathlib, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent; O = H / 'outputs'


def load(path):
    Y = {}
    for l in open(path):
        r = json.loads(l)
        if r.get('kind') == 'year' and r.get('year') == 2036: Y.setdefault((r['seed'], r['traj']), {})[r['scen']] = r['inc_lt2']
    return Y


S = {'6mo': load(O / 'raw_6mo.jsonl'), '9mo': {**load(H.parent / '181_india_posterior_booster_forecast/outputs/raw_post_flat.jsonl'), **load(O / 'raw_9mo.jsonl')}}
rows = []
for sch, Y in S.items():
    for (sd, tj), d in Y.items():
        if all(k in d for k in ('U', 'P', 'B2035')): rows.append(dict(sched=sch, seed=sd, traj=tj, ve=1 - d['B2035'] / d['U'], prim=1 - d['P'] / d['U']))
T = pd.DataFrame(rows); T.to_csv(O / 've_by_draw.csv', index=False)
out = ['2036 under-2 VE, 2035 booster, India posterior draws (exp181 draws), course take 0.6, booster take 0.85']
fig, ax = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
for j, tj in enumerate(('fast', 'mid', 'slow', 'none')):
    a = T[(T.traj == tj) & (T.sched == '6mo')].set_index('seed'); b = T[(T.traj == tj) & (T.sched == '9mo')].set_index('seed'); ids = a.index.intersection(b.index)
    a, b = a.loc[ids], b.loc[ids]; ax[j].scatter(100 * b.ve, 100 * a.ve, s=12); ax[j].plot([30, 100], [30, 100], 'k:', lw=.8); ax[j].axhline(75, color='r', lw=.5); ax[j].axvline(75, color='r', lw=.5); ax[j].set_title(f'{tj} decline (n={len(ids)})'); ax[j].set_xlabel('9-month booster VE (%)')
    out.append(f'{tj}: n={len(ids)}; median 9mo {100 * b.ve.median():.1f}, 6mo {100 * a.ve.median():.1f}, diff {100 * (a.ve - b.ve).median():.2f} (mean {100 * (a.ve - b.ve).mean():.2f}); share >=75%: 9mo {100 * (b.ve >= .75).mean():.0f}%, 6mo {100 * (a.ve >= .75).mean():.0f}%; primary-only median {100 * b.prim.median():.1f}; increment (9mo) mean {100 * (b.ve - b.prim).mean():.1f}, median {100 * (b.ve - b.prim).median():.1f}; 5-95% of 9mo VE {100 * b.ve.quantile(.05):.0f}-{100 * b.ve.quantile(.95):.0f}')
ax[0].set_ylabel('6-month booster VE (%)'); fig.tight_layout(); fig.savefig(H / 'figures/six_vs_nine.png', dpi=110)
(O / 'summary_6v9.txt').write_text('\n'.join(out)); print('\n'.join(out))
