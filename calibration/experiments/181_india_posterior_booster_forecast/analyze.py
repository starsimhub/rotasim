"""Exp 181 analysis: 2036 and 2045 under-2 VE (primary only and with the 2035 booster) over the 60 posterior draws, by decline; share >= 75%; rank correlation of VE with the sampled parameters. Writes outputs/ve_by_draw.csv, outputs/forecast_summary.txt, figures/booster_ve_draws.png."""
import json, pathlib, numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent; O = H / 'outputs'
D = json.load(open(O / 'draws_flat.json')); Y = {}; K = {}
for l in open(O / 'raw_post_flat.jsonl'):
    r = json.loads(l)
    if r['kind'] == 'year' and r['year'] in (2036, 2045): Y.setdefault((r['seed'], r['traj'], r['year']), {})[r['scen']] = r['inc_lt2']
    if r['kind'] == 'kfit': K[(r['seed'], r['traj'])] = (r['k'], r['sse'])
rows = []
for (sd, tj, yr), d in Y.items():
    rows.append(dict(draw=sd, traj=tj, year=yr, prim=1 - d['P'] / d['U'], boost=1 - d['B2035'] / d['U']))
T = pd.DataFrame(rows); T.to_csv(O / 've_by_draw.csv', index=False); out = []
for yr in (2036, 2045):
    for tj in ('fast', 'slow', 'none'):
        d = T[(T.traj == tj) & (T.year == yr)]; q = lambda c, p: 100 * d[c].quantile(p)
        out.append(f"{yr} {tj}: n={len(d)}; booster VE median {q('boost', .5):.0f}% 50% [{q('boost', .25):.0f}, {q('boost', .75):.0f}] 90% [{q('boost', .05):.0f}, {q('boost', .95):.0f}]; share >=75%: {100 * (d.boost >= .75).mean():.0f}%; primary only median {q('prim', .5):.0f}% 90% [{q('prim', .05):.0f}, {q('prim', .95):.0f}]; increment median {100 * (d.boost - d.prim).median():.0f}")
names = list(next(iter(D.values()))['bp']); P = pd.DataFrame({sd: D[f'post_flat_{sd}']['bp'] for sd in T.draw.unique()}).T
out.append('\nSpearman rank correlation of 2036 booster VE with sampled parameter (60 draws):')
for tj in ('fast', 'slow', 'none'):
    d = T[(T.traj == tj) & (T.year == 2036)].set_index('draw').boost; c = {n: spearmanr(P.loc[d.index, n], d)[0] for n in names}
    out.append(f"  {tj}: " + ', '.join(f"{n} {v:+.2f}" for n, v in sorted(c.items(), key=lambda kv: -abs(kv[1]))[:6]))
ks = pd.DataFrame([dict(draw=k[0], traj=k[1], k=v[0], sse=v[1]) for k, v in K.items()]); out.append(f"\nfast-decline decay constant k: median {ks[ks.traj == 'fast'].k.median():.3f}, max {ks[ks.traj == 'fast'].k.max():.3f} (bound 0.5); sse median {ks[ks.traj == 'fast'].sse.median():.2f}, max {ks[ks.traj == 'fast'].sse.max():.2f}")
(O / 'forecast_summary.txt').write_text('\n'.join(out)); print('\n'.join(out))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.2, 1]))
rng = np.random.default_rng(0)
for i, (tj, c) in enumerate((('fast', 'C0'), ('slow', 'C1'), ('none', 'C3'))):
    d = T[(T.traj == tj) & (T.year == 2036)]
    for off, col, lab in ((-.18, 'prim', 'primary only'), (.18, 'boost', '+ 2035 booster')):
        v = 100 * d[col].values; ax[0].scatter(i + off + rng.uniform(-.07, .07, len(v)), v, s=14, color=c, alpha=.55 if col == 'prim' else .9, marker='o' if col == 'boost' else 's')
        ax[0].plot([i + off - .12, i + off + .12], [np.median(v)] * 2, 'k', lw=2)
ax[0].axhline(75, color='k', ls=':', lw=.9); ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['fast decline', 'slow decline', 'no decline']); ax[0].set_ylabel('2036 under-2 symptomatic VE (%)'); ax[0].set_title('60 posterior draws (squares: primary only, circles: with booster; bars = medians)', fontsize=9)
d = T[(T.traj == 'none') & (T.year == 2036)].set_index('draw').boost; cs = pd.Series({n: spearmanr(P.loc[d.index, n], d)[0] for n in names}).sort_values()
ax[1].barh(cs.index, cs.values, color='C3'); ax[1].axvline(0, color='k', lw=.6); ax[1].set_xlabel('Spearman correlation with 2036 booster VE, no decline'); ax[1].tick_params(axis='y', labelsize=8)
fig.tight_layout(); fig.savefig(H / 'figures/booster_ve_draws.png', dpi=110)
