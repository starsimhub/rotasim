"""Exp 175: (A) cap 100 refits vs exp174 (cap 30); (B) fast-decline booster-2035 VE with k searched on 0-0.5 for the exp172 (cap 10), exp174 (cap 30) and exp175 (cap 100) fits, against the k <= 0.12 forecasts of exp173/174.
Writes outputs/cap100_summary.txt, outputs/cap100_forecast_table.csv, figures/k_bound_and_cap100.png."""
import json, pathlib, collections
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; (HERE / 'figures').mkdir(exist_ok=True)
YEARS = list(range(2022, 2051)); IY = {y: i for i, y in enumerate(YEARS)}; ld = lambda p: json.loads(open(p).readline())
L = ['Fits: exp174 (cap 30) -> exp175 (cap 100), tight variants']
for s in ('india', 'bangladesh'):
    a, b = ld(EXPS / f'174_hasso_infnum_beta_cap30/outputs/fits_{s}_infnum_tight.jsonl'), ld(HERE / f'outputs/fits_{s}_infnum_tight.jsonl')
    L.append(f"  {s}: nh {a['nh_logL']:.2f} -> {b['nh_logL']:.2f} ({b['nh_logL'] - a['nh_logL']:+.2f}); VE1 {a['ve1']:.3f} -> {b['ve1']:.3f}; VE2 {a['ve2']:.3f} -> {b['ve2']:.3f}; base_beta {np.exp(a['best_params']['log_base_beta']):.1f} -> {np.exp(b['best_params']['log_base_beta']):.1f}; maternal {a['mat_mean_d']:.0f} -> {b['mat_mean_d']:.0f} d; wall {b['wall_s']:.0f} s")
def curves(p, keyf, fast_only=True):
    inc0 = {}; inc = collections.defaultdict(lambda: collections.defaultdict(dict)); kk = {}
    for l in open(p):
        r = json.loads(l)
        if r.get('infeasible') or r['traj'] != 'fast' or abs((r.get('take') or .6) - .6) > 1e-9: continue
        k = keyf(r)
        if k is None: continue
        if r['kind'] == 'burnin': inc0[k] = r['inc0']
        elif r['kind'] == 'kfit': kk[k] = (r['k'], r.get('sse'))
        elif r['kind'] == 'year': inc[k][r['scen']][r['year']] = r['inc_lt2']
    o = {}
    for k, d in inc.items():
        U = np.array([d['U'][y] for y in YEARS]); B = np.array([d['B2035'].get(y, np.nan) for y in YEARS]); o[k] = np.where(U >= .05 * inc0[k], 1 - B / np.maximum(U, 1e-12), np.nan)
    return o, kk
new, knew = curves(HERE / 'outputs/raw_forecast.jsonl', lambda r: (r['site'], r['grp'].split('|')[1], r['grp'].split('|')[2]))
bound = {}
o, _ = curves(EXPS / '173_hasso_refit_booster_headroom/outputs/raw_results.jsonl', lambda r: (r['site'], r['grp'].split('|')[1], 'c10') if r['grp'].startswith('refit172') else None); bound.update(o)
o, _ = curves(EXPS / '174_hasso_infnum_beta_cap30/outputs/raw_forecast.jsonl', lambda r: (r['site'], r['grp'].split('|')[1], 'c30')); bound.update(o)
fy = lambda c: next((y for y, x in zip(YEARS, c) if np.isfinite(x) and x >= .75), None)
CSV = ['site,variant,cap,k_bound,VE_2036,VE_2045,first_year_ge_75,k,k_sse']; L += ['', 'Fast decline, booster 2035, course take 0.6: 2036 / 2045 VE and first year at or above 75% with k <= 0.12 (exp173/174) and k <= 0.5 (here); k and its squared error']
for k in sorted(new):
    if k[2] == 'c100' and k[0] != 'bangladesh': continue
    b = bound.get(k); kv, ss = knew[k]
    if b is not None: CSV.append(f'{k[0]},{k[1]},{k[2]},0.12,{b[IY[2036]]:.4f},{b[IY[2045]]:.4f},{fy(b) or ""},,')
    CSV.append(f'{k[0]},{k[1]},{k[2]},0.5,{new[k][IY[2036]]:.4f},{new[k][IY[2045]]:.4f},{fy(new[k]) or ""},{kv:.4f},{ss:.3f}')
    L.append(f"  {k[0]:10s} {k[1]:5s} {k[2]:4s}: k<=0.12 " + (f'{100 * b[IY[2036]]:.0f}% / {100 * b[IY[2045]]:.0f}% first {fy(b) or "never"}' if b is not None else '-') + f" | k<=0.5 {100 * new[k][IY[2036]]:.0f}% / {100 * new[k][IY[2045]]:.0f}% first {fy(new[k]) or 'never'}; k {kv:.3f} sse {ss:.2f}")
(HERE / 'outputs/cap100_summary.txt').write_text('\n'.join(L)); (HERE / 'outputs/cap100_forecast_table.csv').write_text('\n'.join(CSV) + '\n'); print('\n'.join(L))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True); col = dict(c10='#4C78A8', c30='#F58518', c100='#54A24B')
for a, (s, v) in zip(ax, (('india', 'tight'), ('bangladesh', 'tight'), ('bangladesh', 'wide'))):
    for cap in ('c10', 'c30', 'c100'):
        k = (s, v, cap)
        if k in new: a.plot(YEARS, 100 * new[k], color=col[cap], lw=2.2, label=f'cap {cap[1:]}, k up to 0.5')
        if k in bound: a.plot(YEARS, 100 * bound[k], color=col[cap], lw=1.4, ls=':', label=f'cap {cap[1:]}, k up to 0.12')
    a.axhline(75, color='#999', ls=':', lw=1); a.axvline(2035, color='#bbb', ls=':', lw=1); a.set_xlim(2033, 2050); a.set_ylim(0, 102); a.set_xticks(range(2035, 2051, 5)); a.set_title(f'{s.capitalize()} {v}, fast decline', loc='left'); a.set_xlabel('Year')
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
ax[0].set_ylabel('Under-2 VE, booster 2035 (%)'); ax[1].legend(frameon=False, fontsize=8, loc='lower right'); fig.suptitle('Fast-decline booster VE by base_beta cap and decay-constant bound (course take 0.6, one fit per panel)', x=0.01, ha='left'); fig.tight_layout(); fig.savefig(HERE / 'figures/k_bound_and_cap100.png', dpi=150)
