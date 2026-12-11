"""Exp 173: booster headroom with the exp172 Hasso infnum refits vs the fits they replace (exp167/168 Malawi, exp170 India and Bangladesh), course take 0.6.
Writes outputs/refit_headroom_table.csv, outputs/refit_headroom_summary.txt, figures/refit_headroom.png."""
import json, pathlib, collections
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
GOAL = 0.75; YEARS = list(range(2022, 2051)); IY = {y: j for j, y in enumerate(YEARS)}; TAKE = 0.6
def recs(path, traj=None, grp_ok=None, site_ok=None, label=None):
    for l in open(path):
        r = json.loads(l)
        if r.get('infeasible') or (r.get('take') is not None and abs(r['take'] - TAKE) > 1e-9): continue
        if grp_ok and not grp_ok(r['grp']) or (site_ok and r['site'] != site_ok): continue
        r['traj'] = traj or r['traj']; r['label'] = label; yield r
SRC = []
for tr, f in (('fast', '167_malawi_booster_take_headroom/outputs/raw_results.jsonl'), ('slow', '168_malawi_booster_headroom_slow_decline/outputs/raw_slow.jsonl'), ('none', '168_malawi_booster_headroom_slow_decline/outputs/raw_none.jsonl')):
    SRC.append(recs(EXPS / f, traj=tr, grp_ok=lambda g: g == 'hasso_its|infnum', site_ok='malawi', label='replaced fit (exp127 ITS)'))
SRC.append(recs(EXPS / '170_bgd_india_booster_take_decline_sweeps/outputs/raw_results.jsonl', grp_ok=lambda g: g == 'hasso_shape|infnum', label='replaced fit (shape-only)'))
SRC.append(recs(HERE / 'outputs/raw_results.jsonl', grp_ok=lambda g: g.startswith('refit172'), label=None))
inc0, inc, snap22 = {}, collections.defaultdict(lambda: collections.defaultdict(dict)), {}
for it in SRC:
    for r in it:
        lab = r['label'] or ('refit ' + r['grp'].split('|')[1]); k = (r['site'], lab, r['traj'], r['seed'])
        if r['kind'] == 'burnin': inc0[k] = r['inc0']
        elif r['kind'] == 'year':
            inc[k][r['scen']][r['year']] = r['inc_lt2']
            if r['year'] == 2022 and r['scen'] in ('U', 'P') and 'ir_symp' in r: snap22[(k, r['scen'])] = r
curves = {}
for k, d in inc.items():
    U = np.array([d['U'][y] for y in YEARS]); P = np.array([d['P'][y] for y in YEARS]); valid = U >= 0.05 * inc0[k]; rec = dict(VE_P=np.where(valid, 1 - P / np.maximum(U, 1e-12), np.nan))
    for tb in (2035, 2040):
        B = np.array([d[f'B{tb}'].get(y, np.nan) for y in YEARS]); rec[f'VE_B{tb}'] = np.where(valid & np.isfinite(B), 1 - B / np.maximum(U, 1e-12), np.nan)
    curves[k] = rec
SITES = ['malawi', 'india', 'bangladesh']; TR = ['fast', 'slow', 'none']; LABS = ['replaced fit (exp127 ITS)', 'replaced fit (shape-only)', 'refit wide', 'refit tight']
def fits(site, lab, tr): return [(k, v) for k, v in curves.items() if k[:3] == (site, lab, tr)]
L = []; CSV = ['site,label,traj,seed,primary_2036,booster_2036,primary_2045,booster_2045,first_year_ge_75,ever_ge_75']
for site in SITES:
    for tr in TR:
        L.append(f'--- {site}, {tr} decline, course take 0.6, booster 2035: per fit [primary-only -> booster] in 2036 and 2045; first year at or above 75%')
        for lab in LABS:
            for k, v in fits(site, lab, tr):
                b = v['VE_B2035']; p = v['VE_P']; ok = np.isfinite(b) & (b >= GOAL); fy = YEARS[int(np.argmax(ok))] if ok.any() else None
                L.append(f'  {lab:28s} seed {k[3]}: 2036 {100 * p[IY[2036]]:.0f}% -> {100 * b[IY[2036]]:.0f}% | 2045 {100 * p[IY[2045]]:.0f}% -> {100 * b[IY[2045]]:.0f}% | first >= 75%: {fy or "never"}')
                CSV.append(f'{site},{lab},{tr},{k[3]},{p[IY[2036]]:.4f},{b[IY[2036]]:.4f},{p[IY[2045]]:.4f},{b[IY[2045]]:.4f},{fy or ""},{int(ok.any())}')
        L.append('')
def under1(k):
    P, U = snap22[(k, 'P')], snap22[(k, 'U')]; ir, iru, pct = np.array(P['ir_symp']), np.array(U['ir_symp']), np.array(P['pct']); w = pct[[0, 1]] / pct[[0, 1]].sum()
    return 1 - float(w @ ir[[0, 1]]) / float(w @ iru[[0, 1]])
L.append('--- Malawi under-1 VE in 2022 (fast trajectory), ITS 0.37 (0.25-0.47)')
for lab in ('replaced fit (exp127 ITS)', 'refit wide', 'refit tight'):
    for k, v in fits('malawi', lab, 'fast'):
        if (k, 'P') in snap22: L.append(f'  {lab:28s} seed {k[3]}: {under1(k):.3f}')
(HERE / 'outputs/refit_headroom_summary.txt').write_text('\n'.join(L)); (HERE / 'outputs/refit_headroom_table.csv').write_text('\n'.join(CSV) + '\n'); print('\n'.join(L))
fig, ax = plt.subplots(3, 3, figsize=(17, 11), sharey=True); col = {'replaced fit (exp127 ITS)': '#999999', 'replaced fit (shape-only)': '#999999', 'refit wide': '#4C78A8', 'refit tight': '#F58518'}
for i, site in enumerate(SITES):
    for j, tr in enumerate(TR):
        a = ax[i, j]
        for lab in LABS:
            F = fits(site, lab, tr)
            if not F: continue
            a.plot(YEARS, 100 * np.nanmedian(np.array([v['VE_B2035'] for _, v in F]), 0), color=col[lab], lw=2.2, ls='--' if lab.startswith('replaced') else '-', label='replaced Hasso fit (Malawi: ITS-anchored exp127; India, Bangladesh: shape-only exp124)' if lab.startswith('replaced') else lab)
        a.axhline(75, color='#999', ls=':', lw=1); a.axvline(2035, color='#bbb', ls=':', lw=1); a.set_xlim(2033, 2050); a.set_ylim(0, 102)
        a.set_title(f"{site.capitalize()}, {dict(fast='fast', slow='slow', none='no')[tr]} decline: booster 2035", loc='left', fontsize=11)
        if i == 2: a.set_xlabel('Year')
        if j == 0: a.set_ylabel('Under-2 symptomatic VE with booster (%)')
        for sp in ('top', 'right'): a.spines[sp].set_visible(False)
h, l = ax[0, 0].get_legend_handles_labels(); ax[2, 0].legend(frameon=False, loc='lower right', fontsize=9)
fig.suptitle('Hasso infnum refits (exp172) against the fits they replace: booster VE at course take 0.6', x=0.01, ha='left', fontsize=12)
fig.tight_layout(); fig.savefig(HERE / 'figures/refit_headroom.png', dpi=150)
