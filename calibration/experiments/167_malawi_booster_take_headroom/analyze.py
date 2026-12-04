"""Exp 167: Malawi <2 y symptomatic VE and headroom above the 75% goal by primary course take (mode B, exp140 machinery).
VE = 1 - incidence ratio to the unvaccinated run, shown while unvaccinated incidence >= 5% of 2022 (as exp140). Writes outputs/headroom_table.csv, outputs/headroom_summary.txt, figures/headroom_by_take.png."""
import json, pathlib, collections
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; (HERE / 'figures').mkdir(exist_ok=True)
GOAL = 0.75; YEARS = list(range(2022, 2051))
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
FAM = lambda g: 'Hasso-curve' if g.startswith('hasso') else 'cohort/surveillance'
burn = {}; yr = collections.defaultdict(lambda: collections.defaultdict(dict)); infeasible = set()
for r in RAW:
    k = (r['take'], r['grp'], r['seed'])
    if r.get('infeasible'): infeasible.add(k)
    elif r['kind'] == 'burnin': burn[k] = r['inc0']
    elif r['kind'] == 'year': yr[k][r['scen']][r['year']] = r['inc_lt2']
rows = []
for k, d in yr.items():
    take, grp, seed = k; inc0 = burn[k]
    U = np.array([d['U'][y] for y in YEARS]); P = np.array([d['P'][y] for y in YEARS]); valid = U >= 0.05 * inc0
    rec = dict(take=take, grp=grp, seed=seed, fam=FAM(grp), VE_P=np.where(valid, 1 - P / np.maximum(U, 1e-12), np.nan))
    for tb in (2035, 2040):
        B = np.array([d[f'B{tb}'].get(y, np.nan) for y in YEARS])
        rec[f'VE_B{tb}'] = np.where(valid & np.isfinite(B), 1 - B / np.maximum(U, 1e-12), np.nan)
    rows.append(rec)
TAKES = sorted({r['take'] for r in rows}, reverse=True); i = {y: j for j, y in enumerate(YEARS)}


def at(key, y, sel): return np.array([r[key][i[y]] for r in sel])


def med_rng(a):
    a = a[np.isfinite(a)]
    return (np.median(a), a.min(), a.max(), len(a)) if len(a) else (np.nan,) * 3 + (0,)


lines = [f'Infeasible (take, fit, seed): {sorted(infeasible) if infeasible else "none"}', '']
csv = ['take,family,booster_year,eval_year,n_fits,median_VE_P,median_VE_booster,min_VE_booster,max_VE_booster,n_ge_75,median_headroom_pts']
for tb in (2035, 2040):
    lines.append(f'== booster {tb}: <2 y symptomatic VE, median [min-max] over fits; n of fits >= 75%')
    for take in TAKES:
        for fam in ('cohort/surveillance', 'Hasso-curve', 'all'):
            sel = [r for r in rows if r['take'] == take and (fam == 'all' or r['fam'] == fam)]
            if not sel: continue
            out = []
            for y in (tb + 1, tb + 5, tb + 10):
                if y > 2050: continue
                b = at(f'VE_B{tb}', y, sel); p = at('VE_P', y, sel); m, lo, hi, n = med_rng(b); mp, *_ = med_rng(p); ge = int(np.sum(b[np.isfinite(b)] >= GOAL))
                out.append(f'{y}: P {100 * mp:.0f}% -> B {100 * m:.0f}% [{100 * lo:.0f}-{100 * hi:.0f}] ({ge}/{n} >= 75%)')
                csv.append(f'{take},{fam},{tb},{y},{n},{mp:.4f},{m:.4f},{lo:.4f},{hi:.4f},{ge},{100 * (m - GOAL):.1f}')
            lines.append(f'  take {take:.1f} {fam:20s} ' + ' | '.join(out))
    lines.append('')
# years with booster VE >= 75% (first year, and number of years while valid), per take, median over fits
lines.append('== duration above 75% (booster 2035 / 2040): median over fits of first year >= 75% and count of valid years >= 75%')
for tb in (2035, 2040):
    for take in TAKES:
        sel = [r for r in rows if r['take'] == take]; firsts, counts = [], []
        for r in sel:
            v = r[f'VE_B{tb}']; ok = np.isfinite(v) & (v >= GOAL)
            counts.append(int(ok.sum())); firsts.append(YEARS[int(np.argmax(ok))] if ok.any() else np.nan)
        f = np.array(firsts, float)
        lines.append(f'  booster {tb} take {take:.1f}: fits ever >= 75%: {int(np.isfinite(f).sum())}/{len(sel)}, median first year {np.nanmedian(f) if np.isfinite(f).any() else "none"}, median valid years >= 75%: {np.median(counts):.0f}')
(HERE / 'outputs/headroom_summary.txt').write_text('\n'.join(lines)); (HERE / 'outputs/headroom_table.csv').write_text('\n'.join(csv) + '\n'); print('\n'.join(lines))

fig, ax = plt.subplots(1, 2, figsize=(14, 5), sharey=True); Y = np.array(YEARS); cols = dict(zip(TAKES, ['#4C78A8', '#F58518', '#B279A2', '#54A24B'][:len(TAKES)]))
for a, tb in zip(ax, (2035, 2040)):
    for take in TAKES:
        sel = [r for r in rows if r['take'] == take]; A = np.array([r[f'VE_B{tb}'] for r in sel]); m = np.nanmedian(A, 0)
        a.plot(Y, 100 * m, color=cols[take], lw=2.2, label=f'Course take {take:.1f}'); a.fill_between(Y, 100 * np.nanmin(A, 0), 100 * np.nanmax(A, 0), color=cols[take], alpha=0.10)
    a.axhline(100 * GOAL, color='#333', ls='--', lw=1); a.axvline(tb, color='#888', ls=':', lw=1); a.set_xlim(tb - 2, 2050); a.set_ylim(0, 102)
    a.set_title(f'Booster from {tb}', loc='left', fontsize=12); a.set_xlabel('Year')
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
ax[0].set_ylabel('Under-2 symptomatic VE with booster (%)'); ax[0].plot([], [], color='#333', ls='--', label='75% goal'); ax[0].legend(frameon=False, loc='lower right')
fig.suptitle('Malawi: headroom above 75% shrinks as the primary course take falls (median and range over 10 fits)', x=0.01, ha='left', fontsize=13)
fig.tight_layout(); fig.savefig(HERE / 'figures/headroom_by_take.png', dpi=150)


# ---- under-1 check against the Malawi ITS anchor (37%, 95% CI 25-47; exp127 definition: age groups 0-1, weights = vaccinated-arm population shares) ----
y22 = collections.defaultdict(dict)
for r in RAW:
    if r.get('kind') == 'year' and r['year'] == 2022 and r['scen'] in ('U', 'P'): y22[(r['take'], r['grp'], r['seed'])][r['scen']] = r


def ve_groups(k, idx):
    P, U = y22[k]['P'], y22[k]['U']; ir, iru, pct = np.array(P['ir_symp']), np.array(U['ir_symp']), np.array(P['pct']); w = pct[idx] / pct[idx].sum()
    return 1 - float(w @ ir[idx]) / float(w @ iru[idx])


ITS_LO, ITS_HI, ITS_T = 0.25, 0.47, 0.37
u1 = ['take,fit,seed,ve_lt1,ve_lt2']; per = collections.defaultdict(list)
for k in sorted(y22):
    v1, v2 = ve_groups(k, [0, 1]), ve_groups(k, [0, 1, 2]); per[k[0]].append(v1); u1.append(f'{k[0]},{k[1]},{k[2]},{v1:.4f},{v2:.4f}')
(HERE / 'outputs/under1_ve_2022.csv').write_text('\n'.join(u1) + '\n')
print('\n== under-1 population VE in 2022 vs ITS 0.37 (0.25-0.47)')
for t in sorted(per, reverse=True):
    v = np.array(per[t]); print(f'  take {t:.1f}: median {np.median(v):.3f} range {v.min():.3f}-{v.max():.3f}; inside CI {int(((v >= ITS_LO) & (v <= ITS_HI)).sum())}/{len(v)}; |median - 0.37| = {abs(np.median(v) - ITS_T):.3f}')
