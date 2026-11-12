"""Exp 150 analysis: <2 y symptomatic VE against unvaccinated symptomatic incidence (burden) for each immune-ingredient variant, and the VE gain from halving burden (interpolated in log incidence between FOI multipliers)."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
MULTS = [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]; IDX = [0, 1, 2]
VARIANTS = ['base', 'mat180', 'sig_lit', 'sig_none', 'sym_lit', 'sym_flat', 'all_lit']
VL = dict(base='fitted (base)', mat180='maternal 180 d', sig_lit='susceptibility literature', sig_none='no natural protection', sym_lit='symptom prob literature', sym_flat='symptom prob flat 0.3', all_lit='all literature')
SL = dict(malawi='Malawi infnum+age', bangladesh='Bangladesh cohort age_binned', india='India cohort age_binned'); SITE = ['malawi', 'bangladesh', 'india']
R = {(r['site'], r['grp'], r['seed'], r['variant'], r['m'], r['scen']): r for r in RAW if not r.get('infeasible')}
fits = sorted({k[:3] for k in R}); rows = []
wl = lambda pct, ir: float((np.array(pct)[IDX] / np.array(pct)[IDX].sum()) @ np.array(ir)[IDX])
for f in fits:
    for v in VARIANTS:
        rec = dict(site=f[0], grp=f[1], seed=f[2], variant=v); ok = True; U, VP, VB, VIP, MF, MS = [], [], [], [], [], []
        for m in MULTS:
            try: ref = R[(*f, v, m, 'ref')]; pr = R[(*f, v, m, 'primary')]; bo = R[(*f, v, m, 'boost')]
            except KeyError: ok = False; break
            u = wl(ref['pct'], ref['ir_symp']); U.append(u)
            VP.append(1 - wl(pr['pct'], pr['ir_symp']) / wl(pr['pct'], ref['ir_symp']))   # same weights, vaccinated population (exp138)
            VB.append(1 - wl(bo['pct'], bo['ir_symp']) / wl(bo['pct'], ref['ir_symp'])); VIP.append(1 - wl(pr['pct'], pr['ir_all']) / wl(pr['pct'], ref['ir_all'])); MF.append(ref['med_first'])
        if not ok: continue
        rec.update(U=np.array(U), VP=np.array(VP), VB=np.array(VB), VIP=np.array(VIP), MF=np.array(MF)); rows.append(rec)
D = pd.DataFrame(rows)


def at_half(r, key):
    """VE at 0.5 x the variant's own m=1 unvaccinated incidence minus VE at m=1 (log-incidence interpolation); NaN if outside the grid."""
    U = r['U']; i1 = MULTS.index(1.0); tgt = 0.5 * U[i1]
    if tgt < U.min(): return np.nan
    o = np.argsort(U); return float(np.interp(np.log(tgt), np.log(U[o]), r[key][o]) - r[key][i1])


D['gainP'] = [at_half(r, 'VP') for _, r in D.iterrows()]; D['gainB'] = [at_half(r, 'VB') for _, r in D.iterrows()]; D['VP1'] = [r['VP'][MULTS.index(1.0)] for _, r in D.iterrows()]; D['VB1'] = [r['VB'][MULTS.index(1.0)] for _, r in D.iterrows()]
D['MF1'] = [r['MF'][MULTS.index(1.0)] for _, r in D.iterrows()]; D['U1'] = [r['U'][MULTS.index(1.0)] for _, r in D.iterrows()]
D.drop(columns=['U', 'VP', 'VB', 'VIP', 'MF']).to_csv(HERE / 'outputs/mechanism_summary.csv', index=False)
COL = dict(base='k', mat180='C0', sig_lit='C1', sig_none='C2', sym_lit='C3', sym_flat='C4', all_lit='C5')
for key, ttl, fn in (('VP', 'primary series only', 've_vs_burden_primary.png'), ('VB', 'primary + blind 9-month booster', 've_vs_burden_booster.png')):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for a, s in zip(ax, SITE):
        for v in VARIANTS:
            sel = D[(D.site == s) & (D.variant == v)]
            if sel.empty: continue
            x = np.median([r['U'] for _, r in sel.iterrows()], 0); y = 100 * np.median([r[key] for _, r in sel.iterrows()], 0)
            a.plot(x, y, '-o', ms=3, color=COL[v], label=VL[v], lw=2 if v == 'base' else 1.3)
        a.set_xscale('log'); a.set_xlabel('unvaccinated <2 y symptomatic incidence (per 100 person-months)'); a.set_ylabel('<2 y symptomatic VE (%)'); a.set_title(SL[s], fontsize=10); a.grid(alpha=0.25)
    ax[0].legend(fontsize=7)
    fig.suptitle(f'VE against burden (each point = a base_beta multiplier 0.25-2; burden falls to the left), {ttl}, coverage 0.85, course take 0.6; median over fits', fontsize=9)
    plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig(HERE / 'figures' / fn, dpi=130); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8)); w = 0.8 / len(SITE)
for j, (key, ttl) in enumerate((('gainP', 'primary only'), ('gainB', 'primary + booster'))):
    for i, s in enumerate(SITE):
        g = [D[(D.site == s) & (D.variant == v)][key].median() * 100 for v in VARIANTS]
        ax[j].bar(np.arange(len(VARIANTS)) + (i - 1) * w, g, w, label=SL[s])
    ax[j].set_xticks(range(len(VARIANTS))); ax[j].set_xticklabels([VL[v] for v in VARIANTS], rotation=30, ha='right', fontsize=8); ax[j].set_ylabel('VE gain when burden halves (points)'); ax[j].set_title(ttl); ax[j].grid(alpha=0.25, axis='y'); ax[j].axhline(0, color='k', lw=0.6)
ax[0].legend(fontsize=7); fig.suptitle('VE gain from halving the unvaccinated symptomatic incidence (from each variant\'s own FOI x1), median over fits', fontsize=10); plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig(HERE / 'figures/ve_gain_from_halving_burden.png', dpi=130)
L = ['VE at FOI x1 (primary / booster, %), VE gain when unvaccinated <2 y symptomatic incidence halves (points, primary / booster), unvaccinated median first-infection age at x1 (months); median over fits [n]']
for s in SITE:
    for v in VARIANTS:
        q = D[(D.site == s) & (D.variant == v)]
        if q.empty: continue
        L.append(f"{SL[s]:30s} {VL[v]:26s} [{len(q)}] VE x1 {100 * q.VP1.median():5.1f} / {100 * q.VB1.median():5.1f} | gain on halving {100 * q.gainP.median():5.1f} / {100 * q.gainB.median():5.1f} | median first infection {q.MF1.median():4.1f} mo | unvax inc {q.U1.median():.2f}")
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
