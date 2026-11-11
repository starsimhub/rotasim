"""Exp 133: India impact and booster on the TN-anchored Hasso fits (exp132), against the exp130 cohort ridges and the unanchored Hasso fits."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E130 = HERE.parent / '130_india_impact_cohort_vs_hasso'
ROLL = {'<2y': [0, 1, 2], '6-23m': [1, 2], '<12m': [0, 1]}
RAW = [json.loads(l) for l in open(E130 / 'outputs/raw_results.jsonl')] + [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
REF = {(r['grp'], r['seed'], r['foi'], r['timing']): r for r in RAW if r['kind'] == 'ref'}
def ve(r, ref, oc, k):
    ir, iru, pct = np.array(r[oc]), np.array(ref[oc]), np.array(r['pct']); idx = ROLL[k]; w = pct[idx] / pct[idx].sum()
    return 1 - float(w @ ir[idx]) / float(w @ iru[idx])
rows = []
for r in RAW:
    if r['kind'] == 'ref' or r.get('infeasible'): continue
    ref = REF[(r['grp'], r['seed'], r['foi'], r['timing'])]
    d = dict(kind=r['kind'], grp=r['grp'], seed=r['seed'], timing=r['timing'], cov=r['cov'], T=r['T'], scen=r['scen'], mat=r['mat_mean_d'])
    for oc in ('ir_all', 'ir_symp'):
        for k in ROLL: d[f'{oc}_{k}'] = ve(r, ref, oc, k)
    rows.append(d)
df = pd.DataFrame(rows); df.to_csv(HERE / 'outputs/ve_results_all.csv', index=False)
GR = ['cohort_tn|age_binned', 'hasso_shape|infage', 'hasso_shape|agebinned', 'hasso_shape|infnum', 'hasso_shape|mono', 'hasso_tn|infage', 'hasso_tn|agebinned', 'hasso_tn|infnum', 'hasso_tn|mono']
def mr(s): return 'n/a' if len(s) == 0 else f'{100 * s.median():.1f} [{100 * s.min():.1f}, {100 * s.max():.1f}]'
imp = df[df.kind == 'impact']; b = df[df.kind == 'boost']; L = []
L.append('FITS (exp132): per-seed joint logL, fitted course take, cohort VE (6-23 m), maternal duration; exp124 shape logL for the same structure')
for m in ('infage', 'agebinned', 'infnum', 'mono'):
    o = max(json.loads(l)['joint_logL'] for l in open(HERE.parent / f'124_hasso_hospital_age_by_site/outputs/fits_india_{m}_shape.jsonl'))
    for l in open(HERE.parent / f'132_india_hasso_tn_anchor/outputs/fits_india_{m}_tn.jsonl'):
        r = json.loads(l); L.append(f"  {m:9s} seed {r['seed']} joint {r['joint_logL']:.2f} shape {r['nh_logL']:.2f} (exp124 best {o:.2f}, change {r['nh_logL'] - o:+.2f}) VE {100 * r['ve1']:.1f}% take {r['course_take']:.2f} mat {r['mat_mean_d']:.0f} d")
L += ['', 'NO-BOOSTER <2y SYMPTOMATIC VE (%), coverage 0.85, common take 0.5 / 0.6 (median [min, max] over seeds)']
for T in (0.5, 0.6): L += [f'take {T}:'] + [f"   {g:24s} {mr(imp[(imp.grp == g) & np.isclose(imp['T'], T) & np.isclose(imp['cov'], 0.85)]['ir_symp_<2y'])}" for g in GR]
L += ['', 'AT EACH RIDGE\'S OWN FITTED TAKE (cov 0.85, <2y symptomatic): cohort_tn 0.67-0.73; hasso_tn per seed']
for g in ('cohort_tn|age_binned', 'hasso_tn|infage', 'hasso_tn|agebinned', 'hasso_tn|infnum', 'hasso_tn|mono'):
    v = []; tk = []
    for seed, s in imp[(imp.grp == g) & np.isclose(imp['cov'], 0.85)].groupby('seed'):
        off = s[~s['T'].isin([0.4, 0.5, 0.6, 0.7, 0.8])]
        t = off['T'].iloc[0] if len(off) else s['T'].iloc[0]
        if len(off) == 0:   # fitted take on the grid: take it from the fit files
            continue
        v.append(s[np.isclose(s['T'], t)]['ir_symp_<2y'].iloc[0]); tk.append(round(t, 2))
    L.append(f'   {g:24s} {mr(pd.Series(v))} at takes {sorted(tk)} (n={len(v)}; fits whose take falls on the 0.4-0.8 grid are excluded here)')
L += ['', 'BOOSTER blind, <2y SYMPTOMATIC increment (points), primary 0.85, MCV1 0.97, take 0.6; 6mo / 9mo; and rule order']
inc = {}
for tm in ('6mo', '9mo'):
    for g in GR:
        bb = b[(b.grp == g) & (b.timing == tm) & np.isclose(b['cov'], 0.85) & np.isclose(b['T'], 0.6)]; no = bb[bb.scen == 'none'].set_index('seed')['ir_symp_<2y']
        inc[(tm, g)] = bb[bb.scen == 'blind'].set_index('seed')['ir_symp_<2y'] - no
        order = bb.groupby('scen')['ir_symp_<2y'].median().sort_values(ascending=False).index
        L.append(f"{tm} {g:24s} none {mr(no)} -> blind +{mr(inc[(tm, g)])}   order {' > '.join(order)}")
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
lab = ['cohort TN\nage_binned', 'Hasso\ninfage', 'Hasso\nagebinned', 'Hasso\ninfnum', 'Hasso\nmono', 'Hasso+TN\ninfage', 'Hasso+TN\nagebinned', 'Hasso+TN\ninfnum', 'Hasso+TN\nmono']; col = ['C0', 'C4', 'C1', 'C3', 'C2', 'C4', 'C1', 'C3', 'C2']
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
for i, g in enumerate(GR):
    v = imp[(imp.grp == g) & np.isclose(imp['T'], 0.6) & np.isclose(imp['cov'], 0.85)].groupby('seed')['ir_symp_<2y'].first(); ax[0].scatter([i] * len(v), 100 * v, color=col[i], s=26, facecolor=col[i] if i in (0, 5, 6, 7, 8) else 'white')
    for tm, mk, off in (('6mo', 'o', -0.12), ('9mo', 's', 0.12)): v = inc[(tm, g)]; ax[1].scatter([i + off] * len(v), 100 * v, color=col[i], marker=mk, s=24, facecolor=col[i] if tm == '9mo' else 'white')
for a, t in zip(ax, ['No-booster <2y symptomatic VE, take 0.6, cov 0.85 (hollow: unanchored Hasso)', 'Blind booster increment, take 0.6, primary 0.85 (hollow 6 mo, filled 9 mo)']):
    a.set_title(t, fontsize=9); a.set_xticks(range(9)); a.set_xticklabels(lab, fontsize=6.5)
ax[0].set_ylabel('VE (%)'); ax[1].set_ylabel('points'); plt.tight_layout(); plt.savefig(HERE / 'figures/india_tn_anchor_impact.png', dpi=130)
