"""Exp 168: Malawi <2 y symptomatic VE and headroom above 75% by primary course take under fast (exp167), slow (-1.45%/yr, mode B) and no burden decline.
VE = 1 - incidence ratio to the unvaccinated run (masked where unvaccinated incidence < 5% of 2022, as exp140). Writes outputs/headroom_slow_none_table.csv, outputs/headroom_slow_none_summary.txt, figures/headroom_by_scenario.png."""
import json, pathlib, collections
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; (HERE / 'figures').mkdir(exist_ok=True)
GOAL = 0.75; YEARS = list(range(2022, 2051)); IY = {y: j for j, y in enumerate(YEARS)}
SRC = {'fast (-4.29%/yr, exp167)': HERE.parent / '167_malawi_booster_take_headroom/outputs/raw_results.jsonl', 'slow (-1.45%/yr)': HERE / 'outputs/raw_slow.jsonl', 'no decline': HERE / 'outputs/raw_none.jsonl'}
FAM = lambda g: 'Hasso-curve' if g.startswith('hasso') else 'cohort/surveillance'


def load(path):
    burn, yr = {}, collections.defaultdict(lambda: collections.defaultdict(dict))
    for l in open(path):
        r = json.loads(l); k = (r['take'], r['grp'], r['seed'])
        if r.get('infeasible'): raise SystemExit(f'infeasible fit {k} in {path}')
        if r['kind'] == 'burnin': burn[k] = r['inc0']
        elif r['kind'] == 'year': yr[k][r['scen']][r['year']] = r['inc_lt2']
    rows = []
    for k, d in yr.items():
        U = np.array([d['U'][y] for y in YEARS]); P = np.array([d['P'][y] for y in YEARS]); valid = U >= 0.05 * burn[k]
        rec = dict(take=k[0], grp=k[1], seed=k[2], fam=FAM(k[1]), VE_P=np.where(valid, 1 - P / np.maximum(U, 1e-12), np.nan))
        for tb in (2035, 2040):
            B = np.array([d[f'B{tb}'].get(y, np.nan) for y in YEARS]); rec[f'VE_B{tb}'] = np.where(valid & np.isfinite(B), 1 - B / np.maximum(U, 1e-12), np.nan)
        rows.append(rec)
    return rows


DATA = {n: load(p) for n, p in SRC.items()}; TAKES = sorted({r['take'] for r in DATA['no decline']}, reverse=True)


def stat(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return (np.median(a), a.min(), a.max(), len(a)) if len(a) else (np.nan, np.nan, np.nan, 0)


L = []; CSV = ['scenario,take,booster_year,eval_year,n_fits,median_VE_primary,median_VE_booster,min_VE_booster,max_VE_booster,n_ge_75']
for tb in (2035, 2040):
    L.append(f'===== booster {tb}: <2 y symptomatic VE with booster, median [min-max] over the 10 fits; fits >= 75%')
    for sc, rows in DATA.items():
        for take in TAKES:
            sel = [r for r in rows if r['take'] == take]
            if not sel: continue
            parts = []
            for y in (tb + 1, tb + 5, tb + 10):
                if y > 2050: continue
                b = np.array([r[f'VE_B{tb}'][IY[y]] for r in sel]); p = np.array([r['VE_P'][IY[y]] for r in sel]); m, lo, hi, n = stat(b); mp = stat(p)[0]
                ge = int(np.sum(b[np.isfinite(b)] >= GOAL)); parts.append(f'{y}: P {100 * mp:.0f}% -> B {100 * m:.0f}% [{100 * lo:.0f}-{100 * hi:.0f}] ({ge}/{n})')
                CSV.append(f'{sc},{take},{tb},{y},{n},{mp:.4f},{m:.4f},{lo:.4f},{hi:.4f},{ge}')
            firsts, mx = [], []
            for r in sel:
                v = r[f'VE_B{tb}']; ok = np.isfinite(v) & (v >= GOAL); firsts.append(YEARS[int(np.argmax(ok))] if ok.any() else np.nan); mx.append(np.nanmax(v))
            f = np.array(firsts, float); nreach = int(np.isfinite(f).sum())
            parts.append(f'ever >= 75%: {nreach}/{len(sel)}, median first year {int(np.nanmedian(f)) if nreach else "never"}, highest any fit/year {100 * np.nanmax(mx):.0f}%')
            L.append(f'  {sc:26s} take {take:.1f} | ' + ' | '.join(parts))
        L.append('')
(HERE / 'outputs/headroom_slow_none_summary.txt').write_text('\n'.join(L)); (HERE / 'outputs/headroom_slow_none_table.csv').write_text('\n'.join(CSV) + '\n'); print('\n'.join(L))

cols = dict(zip(TAKES, ['#4C78A8', '#F58518', '#B279A2', '#54A24B'])); fig, ax = plt.subplots(2, 3, figsize=(17, 8.5), sharey=True)
for j, (sc, rows) in enumerate(DATA.items()):
    for i, tb in enumerate((2035, 2040)):
        a = ax[i, j]
        for take in TAKES:
            A = np.array([r[f'VE_B{tb}'] for r in rows if r['take'] == take]); a.plot(YEARS, 100 * np.nanmedian(A, 0), color=cols[take], lw=2.2, label=f'Course take {take:.1f}'); a.fill_between(YEARS, 100 * np.nanmin(A, 0), 100 * np.nanmax(A, 0), color=cols[take], alpha=0.10)
        a.axhline(100 * GOAL, color='#333', ls='--', lw=1); a.axvline(tb, color='#888', ls=':', lw=1); a.set_xlim(tb - 2, 2050); a.set_ylim(0, 102)
        a.set_title(f'{sc}: booster from {tb}', loc='left', fontsize=11)
        if i == 1: a.set_xlabel('Year')
        for sp in ('top', 'right'): a.spines[sp].set_visible(False)
    ax[0, 0].set_ylabel('Under-2 symptomatic VE with booster (%)'); ax[1, 0].set_ylabel('Under-2 symptomatic VE with booster (%)')
ax[0, 0].plot([], [], color='#333', ls='--', label='75% goal'); ax[0, 0].legend(frameon=False, loc='lower right', fontsize=9)
fig.suptitle('Malawi: a slower burden decline delays or prevents reaching 75% (median and range over 10 fits)', x=0.01, ha='left', fontsize=13)
fig.tight_layout(); fig.savefig(HERE / 'figures/headroom_by_scenario.png', dpi=150)
