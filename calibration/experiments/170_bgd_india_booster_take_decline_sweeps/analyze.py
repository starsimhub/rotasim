"""Exp 170: Bangladesh and India booster headroom vs primary course take under fast / slow / no burden decline.
Writes outputs/headroom_table.csv, outputs/headroom_summary.txt, figures/headroom_by_site_scenario.png."""
import json, pathlib, collections
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; (HERE / 'figures').mkdir(exist_ok=True)
GOAL = 0.75; YEARS = list(range(2022, 2051)); IY = {y: j for j, y in enumerate(YEARS)}
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
inc0, inc, infeasible = {}, collections.defaultdict(lambda: collections.defaultdict(dict)), set()
for r in RAW:
    k = (r['site'], r['traj'], r['take'], r['grp'], r['seed'])
    if r.get('infeasible'): infeasible.add(k); continue
    if r['kind'] == 'burnin': inc0[k] = r['inc0']
    elif r['kind'] == 'year': inc[k][r['scen']][r['year']] = r['inc_lt2']
curves = {}
for k, d in inc.items():
    U = np.array([d['U'][y] for y in YEARS]); P = np.array([d['P'][y] for y in YEARS]); valid = U >= 0.05 * inc0[k]
    rec = dict(VE_P=np.where(valid, 1 - P / np.maximum(U, 1e-12), np.nan))
    for tb in (2035, 2040):
        B = np.array([d[f'B{tb}'].get(y, np.nan) for y in YEARS]); rec[f'VE_B{tb}'] = np.where(valid & np.isfinite(B), 1 - B / np.maximum(U, 1e-12), np.nan)
    curves[k] = rec
SITES = ['bangladesh', 'india']; TR = ['fast', 'slow', 'none']; TAKES = sorted({k[2] for k in curves}, reverse=True)
def sel(site, tr, T): return [v for k, v in curves.items() if k[:3] == (site, tr, T)]
def stat(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return (np.median(a), a.min(), a.max(), len(a)) if len(a) else (np.nan,) * 3 + (0,)
L = ['Infeasible fits (site, traj, take, fit, seed): ' + (str(sorted(infeasible)) if infeasible else 'none'), '']
CSV = ['site,traj,take,booster_year,eval_year,n_fits,median_VE_primary,median_VE_booster,min_VE_booster,max_VE_booster,n_ge_75,median_first_year_ge_75,n_ever_ge_75']
for tb in (2035, 2040):
    L.append(f'===== booster {tb}: <2 y symptomatic VE, median [min-max] over fits; P = primary only, B = with booster')
    for site in SITES:
        for tr in TR:
            for T in TAKES:
                S = sel(site, tr, T)
                if not S: continue
                parts = []
                for y in (tb + 1, tb + 10):
                    if y > 2050: continue
                    b = np.array([v[f'VE_B{tb}'][IY[y]] for v in S]); p = np.array([v['VE_P'][IY[y]] for v in S]); md, lo, hi, n = stat(b)
                    parts.append(f'{y}: P {100 * stat(p)[0]:.0f}% -> B {100 * md:.0f}% [{100 * lo:.0f}-{100 * hi:.0f}] ({int(np.sum(b[np.isfinite(b)] >= GOAL))}/{n})')
                firsts = []
                for v in S:
                    ok = np.isfinite(v[f'VE_B{tb}']) & (v[f'VE_B{tb}'] >= GOAL); firsts.append(YEARS[int(np.argmax(ok))] if ok.any() else np.nan)
                f = np.array(firsts, float); nr = int(np.isfinite(f).sum()); mfy = np.nanmedian(f) if nr else np.nan
                parts.append(f'ever >= 75%: {nr}/{len(S)}, median first year {mfy if nr else "never"}')
                L.append(f'  {site:10s} {tr:5s} take {T:.1f} | ' + ' | '.join(parts))
                for y in range(tb + 1, 2051):
                    b = np.array([v[f'VE_B{tb}'][IY[y]] for v in S]); p = np.array([v['VE_P'][IY[y]] for v in S]); md, lo, hi, n = stat(b)
                    CSV.append(f'{site},{tr},{T},{tb},{y},{n},{stat(p)[0]:.4f},{md:.4f},{lo:.4f},{hi:.4f},{int(np.sum(b[np.isfinite(b)] >= GOAL))},{mfy},{nr}')
        L.append('')
(HERE / 'outputs/headroom_summary.txt').write_text('\n'.join(L)); (HERE / 'outputs/headroom_table.csv').write_text('\n'.join(CSV) + '\n'); print('\n'.join(L))

fig, ax = plt.subplots(2, 3, figsize=(17, 8.5), sharey=True); cm = {0.7: '#4C78A8', 0.6: '#333333', 0.5: '#F58518', 0.4: '#54A24B'}
for i, site in enumerate(SITES):
    for j, tr in enumerate(TR):
        a = ax[i, j]
        for T in TAKES:
            S = sel(site, tr, T)
            if not S: continue
            A = np.array([v['VE_B2035'] for v in S]); a.plot(YEARS, 100 * np.nanmedian(A, 0), color=cm[T], lw=2.6 if T == 0.6 else 2, label=f'take {T:g}' + (' (pin)' if T == 0.6 else ''))
        a.axhline(75, color='#999', ls=':', lw=1); a.axvline(2035, color='#bbb', ls=':', lw=1); a.set_xlim(2033, 2050); a.set_ylim(0, 102)
        a.set_title(f"{site.capitalize()}, {dict(fast='fast', slow='slow', none='no')[tr]} decline: booster 2035", loc='left', fontsize=11)
        if i == 1: a.set_xlabel('Year')
        if j == 0: a.set_ylabel('Under-2 symptomatic VE with booster (%)')
        for sp in ('top', 'right'): a.spines[sp].set_visible(False)
ax[0, 0].legend(frameon=False, loc='lower right', fontsize=9)
fig.suptitle('Bangladesh and India: booster VE against 75% by primary course take and burden decline (median over fits)', x=0.01, ha='left', fontsize=12)
fig.tight_layout(); fig.savefig(HERE / 'figures/headroom_by_site_scenario.png', dpi=150)
