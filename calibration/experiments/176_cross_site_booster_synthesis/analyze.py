"""Exp 176 parts A and B: cross-site booster synthesis at course take 0.6 (exp167/168 Malawi, exp170 India and Bangladesh, all structures) and the per-dose take 1 ceiling (this folder's raw_pd1_*.jsonl).
Writes outputs/synthesis_table.csv, outputs/synthesis_summary.txt, figures/site_headroom.png, figures/take1_ceiling.png. Swap results (part C) are analysed in analyze_swap.py."""
import json, pathlib, collections
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; (HERE / 'figures').mkdir(exist_ok=True)
GOAL = .75; YEARS = list(range(2022, 2051)); IY = {y: i for i, y in enumerate(YEARS)}; SITES = ['india', 'malawi', 'bangladesh']; TR = ['fast', 'slow', 'none']
def read(path, traj=None, take=None, site=None):
    for l in open(path):
        r = json.loads(l)
        if r.get('infeasible'): continue
        if take is not None and r.get('take') is not None and abs(r['take'] - take) > 1e-9: continue
        if site and r['site'] != site: continue
        if traj: r['traj'] = traj
        yield r
def curves(recs):
    inc0 = {}; inc = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in recs:
        k = (r['site'], r['grp'], r['seed'], r['traj'])
        if r['kind'] == 'burnin': inc0[k] = r['inc0']
        elif r['kind'] == 'year': inc[k][r['scen']][r['year']] = r['inc_lt2']
    o = {}
    for k, d in inc.items():
        U = np.array([d['U'][y] for y in YEARS]); v = U >= .05 * inc0[k]; P = np.array([d['P'][y] for y in YEARS]); B = np.array([d['B2035'].get(y, np.nan) for y in YEARS])
        o[k] = dict(P=np.where(v, 1 - P / np.maximum(U, 1e-12), np.nan), B=np.where(v, 1 - B / np.maximum(U, 1e-12), np.nan))
    return o
base = {}
for tr, f in (('fast', '167_malawi_booster_take_headroom/outputs/raw_results.jsonl'), ('slow', '168_malawi_booster_headroom_slow_decline/outputs/raw_slow.jsonl'), ('none', '168_malawi_booster_headroom_slow_decline/outputs/raw_none.jsonl')): base.update(curves(read(EXPS / f, traj=tr, take=0.6, site='malawi')))
base.update(curves(read(EXPS / '170_bgd_india_booster_take_decline_sweeps/outputs/raw_results.jsonl', take=0.6)))
fy = lambda c: next((y for y, x in zip(YEARS, c) if np.isfinite(x) and x >= GOAL), None)
def stats(S, key='B', y=2036):
    a = np.array([c[key][IY[y]] for c in S]); return np.nanmedian(a), np.nanmin(a), np.nanmax(a)
L = ['Course take 0.6, blind 9-month booster 2035, under-2 symptomatic VE, median [min-max] over all structures and seeds per site (exp167/168 Malawi, exp170 India and Bangladesh)']; CSV = ['site,decline,n_fits,primary_2036,booster_2036,booster_min_2036,booster_max_2036,increment_2036,booster_2045,n_ever_ge_75,median_first_year']; R = {}
for s in SITES:
    for tr in TR:
        S = [c for k, c in base.items() if k[0] == s and k[3] == tr]; p = stats(S, 'P')[0]; b = stats(S); b45 = stats(S, 'B', 2045)[0]; fys = [fy(c['B']) for c in S]; ev = [x for x in fys if x]; R[(s, tr)] = (S, p, b, b45)
        L.append(f"  {s:10s} {tr:4s} n={len(S):2d} primary 2036 {100 * p:.0f}% -> booster {100 * b[0]:.0f}% [{100 * b[1]:.0f}-{100 * b[2]:.0f}] (+{100 * (b[0] - p):.0f}) | 2045 {100 * b45:.0f}% | ever >= 75%: {len(ev)}/{len(S)}" + (f", median first year {int(np.median(ev))}" if ev else ''))
        CSV.append(f"{s},{tr},{len(S)},{p:.4f},{b[0]:.4f},{b[1]:.4f},{b[2]:.4f},{b[0] - p:.4f},{b45:.4f},{len(ev)},{int(np.median(ev)) if ev else ''}")
cell = {}
for sc in ('pd1_bt085_m043', 'pd1_bt1_m043', 'pd1_bt1_m1'):
    o = curves(read(HERE / f'outputs/raw_{sc}.jsonl'))
    for s in SITES:
        for tr in TR:
            S = [c for k, c in o.items() if k[0] == s and k[3] == tr]; cell[(sc, s, tr)] = (stats(S), stats(S, 'P')[0], len(S), sum(1 for c in S if fy(c['B'])))
L += ['', 'Per-dose take 1 (maternally immune infants m x 1), booster 2035, 2036 VE, median [min-max], fits ever at or above 75%']
for sc in ('pd1_bt085_m043', 'pd1_bt1_m043', 'pd1_bt1_m1'):
    for s in SITES:
        for tr in TR:
            (m, lo, hi), p, n, ev = cell[(sc, s, tr)]; L.append(f"  {sc:15s} {s:10s} {tr:4s} primary {100 * p:.0f}% booster {100 * m:.0f}% [{100 * lo:.0f}-{100 * hi:.0f}] ever {ev}/{n}")
(HERE / 'outputs/synthesis_summary.txt').write_text('\n'.join(L)); (HERE / 'outputs/synthesis_table.csv').write_text('\n'.join(CSV) + '\n'); print('\n'.join(L))
col = dict(india='#4C78A8', malawi='#54A24B', bangladesh='#F58518'); NM = dict(fast='Fast decline', slow='Slow decline', none='No decline')
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
for a, tr in zip(ax, TR):
    for i, s in enumerate(SITES):
        S, p, b, b45 = R[(s, tr)]; a.plot([i - .15, i - .15], [100 * stats(S, 'P')[1], 100 * stats(S, 'P')[2]], color=col[s], lw=2, alpha=.4); a.plot(i - .15, 100 * p, 'o', mfc='white', mec=col[s], ms=9, mew=2)
        a.plot([i + .15, i + .15], [100 * b[1], 100 * b[2]], color=col[s], lw=2); a.plot(i + .15, 100 * b[0], 'o', color=col[s], ms=9)
    a.axhline(75, color='#999', ls=':'); a.set_xticks(range(3)); a.set_xticklabels([s.capitalize() for s in SITES]); a.set_title(NM[tr], loc='left'); a.set_ylim(0, 102)
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
ax[0].set_ylabel('Under-2 VE in 2036 (%)'); ax[0].plot([], [], 'o', mfc='white', mec='k', label='primary only'); ax[0].plot([], [], 'o', color='k', label='with 2035 booster'); ax[0].legend(frameon=False, loc='lower right', fontsize=9)
fig.suptitle('Booster headroom by site at course take 0.6: median and range over fits (all structures)', x=0.01, ha='left'); fig.tight_layout(); fig.savefig(HERE / 'figures/site_headroom.png', dpi=150)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True); x = np.arange(3); w = .26
for a, tr in zip(ax, TR):
    for j, (lab, key, c) in enumerate((('take 0.6 (pinned)', None, '#bbbbbb'), ('per-dose take 1, m = 0.43', 'pd1_bt1_m043', '#4C78A8'), ('per-dose take 1, m = 1', 'pd1_bt1_m1', '#F58518'))):
        v = [100 * (R[(s, tr)][2][0] if key is None else cell[(key, s, tr)][0][0]) for s in SITES]; a.bar(x + (j - 1) * w, v, w, color=c, label=lab)
        for xi, vi in zip(x + (j - 1) * w, v): a.text(xi, vi + 1, f'{vi:.0f}', ha='center', fontsize=8)
    a.axhline(75, color='#666', ls=':'); a.set_xticks(x); a.set_xticklabels([s.capitalize() for s in SITES]); a.set_title(NM[tr], loc='left'); a.set_ylim(0, 108)
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
ax[0].set_ylabel('Median under-2 VE in 2036 with 2035 booster (%)'); ax[0].legend(frameon=False, fontsize=9, loc='lower left'); fig.suptitle('Take ceiling by site (booster take 1 in the take 1 bars)', x=0.01, ha='left'); fig.tight_layout(); fig.savefig(HERE / 'figures/take1_ceiling.png', dpi=150)
