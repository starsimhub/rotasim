"""Exp 171: India booster headroom vs maternal take factor m, course take 0.6 and 0.5, designs A (course take re-pinned) and B (per-dose take fixed at the m=0.43 value),
fast / slow / no decline. Writes outputs/m_sensitivity_table.csv, outputs/m_sensitivity_summary.txt, figures/m_sensitivity.png."""
import json, pathlib, collections
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; (HERE / 'figures').mkdir(exist_ok=True)
GOAL = 0.75; YEARS = list(range(2022, 2051)); IY = {y: j for j, y in enumerate(YEARS)}
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
inc0, inc, infeasible = {}, collections.defaultdict(lambda: collections.defaultdict(dict)), set()
for r in RAW:
    k = (r['scen_traj'], r['take'], r['design'], r['mfac'], r['grp'], r['seed'])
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
COMBOS = sorted({(k[2], k[3]) for k in inc}); SC = ['fast', 'slow', 'none']; TK = sorted({k[1] for k in inc}, reverse=True)
def sel(sc, T, d, m): return [v for k, v in curves.items() if k[:4] == (sc, T, d, m)]
def nfeas(sc, T, d, m): return sum(1 for k in infeasible if k[:4] == (sc, T, d, m))
def stat(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return (np.median(a), a.min(), a.max(), len(a)) if len(a) else (np.nan,) * 3 + (0,)
L = ['Infeasible fits (scenario, take, design, m, fit, seed): ' + (str(sorted(infeasible)) if infeasible else 'none'), '']
CSV = ['scenario,take,design,m,booster_year,eval_year,n_fits,n_infeasible,median_VE_primary,median_VE_booster,min_VE_booster,max_VE_booster,n_ge_75,median_first_year_ge_75,n_ever_ge_75']
for tb in (2035, 2040):
    L.append(f'===== booster {tb}: <2 y symptomatic VE, median [min-max] over feasible fits; P primary only, B with booster')
    for T in TK:
        for sc in SC:
            for design, m in COMBOS:
                S = sel(sc, T, design, m)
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
                parts.append(f'ever >= 75%: {nr}/{len(S)}, median first year {mfy if nr else "never"}' + (f', infeasible {nfeas(sc, T, design, m)}' if nfeas(sc, T, design, m) else ''))
                L.append(f'  take {T:.1f} {sc:5s} design {design} m {m:.2f} | ' + ' | '.join(parts))
                for y in range(tb + 1, 2051):
                    b = np.array([v[f'VE_B{tb}'][IY[y]] for v in S]); p = np.array([v['VE_P'][IY[y]] for v in S]); md, lo, hi, n = stat(b)
                    CSV.append(f'{sc},{T},{design},{m},{tb},{y},{n},{nfeas(sc, T, design, m)},{stat(p)[0]:.4f},{md:.4f},{lo:.4f},{hi:.4f},{int(np.sum(b[np.isfinite(b)] >= GOAL))},{mfy},{nr}')
            L.append('')
(HERE / 'outputs/m_sensitivity_summary.txt').write_text('\n'.join(L)); (HERE / 'outputs/m_sensitivity_table.csv').write_text('\n'.join(CSV) + '\n'); print('\n'.join(L))
fig, ax = plt.subplots(2, 3, figsize=(17, 8.5), sharey=True); cm = {0.2: '#54A24B', 0.43: '#333333', 0.7: '#F58518', 1.0: '#4C78A8'}
for j, sc in enumerate(SC):
    for i, design in enumerate(('A', 'B')):
        a = ax[i, j]
        for m in (0.2, 0.43, 0.7, 1.0):
            d = 'A' if m == 0.43 else design; S = sel(sc, 0.6, d, m)
            if not S: continue
            A = np.array([v['VE_B2035'] for v in S]); a.plot(YEARS, 100 * np.nanmedian(A, 0), color=cm[m], lw=2.2 if m != 0.43 else 2.6, ls='-' if m != 0.43 else '--', label=f'm = {m:g}' + (' (fitted value)' if m == 0.43 else '') + (f' ({len(S)} of 10 fits feasible)' if len(S) < 10 else ''))
        a.axhline(75, color='#999', ls=':', lw=1); a.axvline(2035, color='#bbb', ls=':', lw=1); a.set_xlim(2033, 2050); a.set_ylim(0, 102)
        a.set_title(f"{dict(fast='Fast', slow='Slow', none='No')[sc]} decline, design {design}: booster 2035", loc='left', fontsize=11)
        if i == 1: a.set_xlabel('Year')
        if j == 0: a.set_ylabel('Under-2 symptomatic VE with booster (%)')
        for sp in ('top', 'right'): a.spines[sp].set_visible(False)
ax[0, 0].legend(frameon=False, loc='lower right', fontsize=9)
fig.suptitle('India: booster VE against 75% by maternal take factor m, course take 0.6 (median over 10 fits; A = course take re-pinned, B = per-dose take fixed)', x=0.01, ha='left', fontsize=12)
fig.tight_layout(); fig.savefig(HERE / 'figures/m_sensitivity.png', dpi=150)
