"""Exp 174: compare the beta-cap-30 refits with the exp172 fits (log-lik, anchors, base_beta, maternal duration) and their booster forecasts (course take 0.6, booster 2035) with exp173.
Writes outputs/cap30_fit_table.csv, outputs/cap30_forecast_table.csv, outputs/cap30_summary.txt, figures/cap30_comparison.png."""
import json, pathlib, collections
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent; (HERE / 'figures').mkdir(exist_ok=True)
GOAL = 0.75; YEARS = list(range(2022, 2051)); IY = {y: j for j, y in enumerate(YEARS)}
CELLS = [('malawi', 'wide'), ('india', 'wide'), ('india', 'tight'), ('bangladesh', 'tight')]
ld = lambda p: json.loads(open(p).readline())
L = []; FT = ['site,variant,cap,nh_logL,joint_logL,anchor1,anchor2,base_beta,mat_mean_d,p_U']
def anchors(r): return (r['ve_its'], r['ve_madhi']) if 've_its' in r else (r['ve1'], r['ve2'])
L.append('Fit comparison (cap 10 = exp172, cap 30 = exp174). nh = case-age log-lik. Anchors: Malawi (ITS, Madhi); India (TN VE, -); Bangladesh (PROVIDE Y1, Y2)')
for s, v in CELLS:
    a, b = ld(EXPS / f'172_hasso_infnum_anchor_refit/outputs/fits_{s}_infnum_{v}.jsonl'), ld(HERE / f'outputs/fits_{s}_infnum_{v}.jsonl')
    for cap, r in ((10, a), (30, b)):
        a1, a2 = anchors(r); FT.append(f"{s},{v},{cap},{r['nh_logL']:.2f},{r['joint_logL']:.2f},{a1:.3f},{a2:.3f},{np.exp(r['best_params']['log_base_beta']):.1f},{r['mat_mean_d']:.0f},{r['p_U']:.3f}")
    d1, d2 = anchors(a), anchors(b)
    L.append(f"  {s} {v}: nh {a['nh_logL']:.2f} -> {b['nh_logL']:.2f} ({b['nh_logL'] - a['nh_logL']:+.2f}); joint {a['joint_logL']:.2f} -> {b['joint_logL']:.2f} ({b['joint_logL'] - a['joint_logL']:+.2f}); anchors ({d1[0]:.3f}, {d1[1]:.3f}) -> ({d2[0]:.3f}, {d2[1]:.3f}); base_beta {np.exp(a['best_params']['log_base_beta']):.1f} -> {np.exp(b['best_params']['log_base_beta']):.1f}; maternal {a['mat_mean_d']:.0f} -> {b['mat_mean_d']:.0f} d; p_U {a['p_U']:.3f} -> {b['p_U']:.3f}")
def load_curves(path, pick):
    inc0, inc = {}, collections.defaultdict(lambda: collections.defaultdict(dict))
    for l in open(path):
        r = json.loads(l)
        if r.get('infeasible') or abs((r.get('take') or 0.6) - 0.6) > 1e-9: continue
        k = pick(r)
        if k is None: continue
        if r['kind'] == 'burnin': inc0[k] = r['inc0']
        elif r['kind'] == 'year': inc[k][r['scen']][r['year']] = r['inc_lt2']
    out = {}
    for k, d in inc.items():
        U = np.array([d['U'][y] for y in YEARS]); B = np.array([d['B2035'].get(y, np.nan) for y in YEARS]); valid = U >= 0.05 * inc0[k]
        out[k] = np.where(valid, 1 - B / np.maximum(U, 1e-12), np.nan)
    return out
new = load_curves(HERE / 'outputs/raw_forecast.jsonl', lambda r: (r['site'], r['grp'].split('|')[1], r['traj']))
old = load_curves(EXPS / '173_hasso_refit_booster_headroom/outputs/raw_results.jsonl', lambda r: (r['site'], r['grp'].split('|')[1], r['traj']) if r['grp'].startswith('refit172') else None)
FC = ['site,variant,traj,fit,VE_2036,VE_2045,first_year_ge_75']; fy = lambda c: next((y for y, x in zip(YEARS, c) if np.isfinite(x) and x >= GOAL), None)
L += ['', 'Booster 2035, course take 0.6, under-2 VE: exp173 fit (cap 10) -> exp174 fit (cap 30); first year at or above 75%']
for s, v in CELLS:
    for tr in ('fast', 'slow', 'none'):
        a, b = old[(s, v, tr)], new[(s, v, tr)]
        for lab, c in (('cap10', a), ('cap30', b)): FC.append(f'{s},{v},{tr},{lab},{c[IY[2036]]:.4f},{c[IY[2045]]:.4f},{fy(c) or ""}')
        L.append(f'  {s:10s} {v:5s} {tr:4s}: 2036 {100 * a[IY[2036]]:.0f}% -> {100 * b[IY[2036]]:.0f}% ({100 * (b[IY[2036]] - a[IY[2036]]):+.1f}) | 2045 {100 * a[IY[2045]]:.0f}% -> {100 * b[IY[2045]]:.0f}% ({100 * (b[IY[2045]] - a[IY[2045]]):+.1f}) | first >=75%: {fy(a) or "never"} -> {fy(b) or "never"}')
(HERE / 'outputs/cap30_summary.txt').write_text('\n'.join(L)); (HERE / 'outputs/cap30_fit_table.csv').write_text('\n'.join(FT) + '\n'); (HERE / 'outputs/cap30_forecast_table.csv').write_text('\n'.join(FC) + '\n'); print('\n'.join(L))
fig, ax = plt.subplots(3, 4, figsize=(17, 10.5), sharey='row'); NM = dict(fast='fast decline', slow='slow decline', none='no decline')
for j, (s, v) in enumerate(CELLS):
    for i, tr in enumerate(('fast', 'slow', 'none')):
        a = ax[i, j]; a.plot(YEARS, 100 * old[(s, v, tr)], color='#4C78A8', lw=2.2, label='cap 10 (exp172 fit, exp173 forecast)'); a.plot(YEARS, 100 * new[(s, v, tr)], color='#F58518', lw=2.2, ls='--', label='cap 30 (exp174 fit)')
        a.axhline(75, color='#999', ls=':', lw=1); a.axvline(2035, color='#bbb', ls=':', lw=1); a.set_xlim(2033, 2050); a.set_ylim(0, 102); a.set_title(f'{s.capitalize()} {v}, {NM[tr]}', loc='left', fontsize=11)
        for sp in ('top', 'right'): a.spines[sp].set_visible(False)
        if j == 0: a.set_ylabel('Under-2 VE, booster 2035 (%)')
        a.set_xticks(range(2035, 2051, 5))
        if i == 2: a.set_xlabel('Year')
ax[0, 0].legend(frameon=False, fontsize=9, loc='lower right'); fig.suptitle('Hasso infnum refits: raising the base_beta cap from 10 to 30 (course take 0.6, single fit per panel)', x=0.01, ha='left', fontsize=12)
fig.tight_layout(); fig.savefig(HERE / 'figures/cap30_comparison.png', dpi=150)
