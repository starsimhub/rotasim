"""Exp 128: exp126 grid on the ITS-anchored Hasso fits (exp127), against the exp126 detailed (Madhi-anchored) and unanchored Hasso fits."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; E126 = HERE.parent / '126_malawi_impact_hasso_vs_detailed'
ROLL = {'<2y': [0, 1, 2], '6-23m': [1, 2], '<12m': [0, 1]}
RAW = [json.loads(l) for l in open(E126 / 'outputs/raw_results.jsonl')] + [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
REF = {(r['grp'], r['seed'], r['foi'], r['timing']): r for r in RAW if r['kind'] == 'ref'}
def ve(r, ref, oc, k):
    ir, iru, pct = np.array(r[oc]), np.array(ref[oc]), np.array(r['pct']); idx = ROLL[k]; w = pct[idx] / pct[idx].sum()
    return 1 - float(w @ ir[idx]) / float(w @ iru[idx])
rows = []
for r in RAW:
    if r['kind'] == 'ref' or r.get('infeasible'): continue
    ref = REF[(r['grp'], r['seed'], r['foi'], r['timing'])]
    d = dict(kind=r['kind'], grp=r['grp'], seed=r['seed'], foi=r['foi'], timing=r['timing'], cov=r['cov'], T=r['T'], scen=r['scen'], mat=r['mat_mean_d'])
    for oc in ('ir_all', 'ir_symp'):
        for k in ROLL: d[f'{oc}_{k}'] = ve(r, ref, oc, k)
    rows.append(d)
df = pd.DataFrame(rows); df[['src', 'model']] = df.grp.str.split('|', expand=True); df.to_csv(HERE / 'outputs/ve_results_all.csv', index=False)
SRC = ['detailed_ve', 'hasso_shape', 'hasso_its']; MODELS = ['infage', 'agebinned', 'infnum', 'mono']
def mr(s): return 'n/a' if len(s) == 0 else f'{100 * s.median():.1f} [{100 * s.min():.1f}, {100 * s.max():.1f}]'
imp = df[df.kind == 'impact']; b = df[df.kind == 'boost']; L = []
L.append('FITS: ITS anchor target <12 m population VE 37% (25-47), exp127 fitted values (cov 0.89, take 0.6) and structure logL (shape part)')
for m in MODELS:
    for l in open(HERE.parent / f'127_malawi_hasso_its_anchor/outputs/fits_malawi_{m}_its.jsonl'):
        r = json.loads(l); L.append(f"  {m:9s} seed {r['seed']} joint {r['joint_logL']:.2f} shape {r['nh_logL']:.2f} popVE<12m {100 * r['ve']:.1f} mat {r['mat_mean_d']:.0f} d")
L += ['', 'NO-BOOSTER SYMPTOMATIC VE (%), cov 0.89, take 0.6, FOI x1: <12m  /  <2y  (median [min, max] over seeds)']
for m in MODELS:
    L.append(f'{m:9s} ' + '   '.join(f"{s}: {mr(imp[(imp.model == m) & (imp.src == s) & (imp.foi == 1.0) & np.isclose(imp['T'], 0.6) & np.isclose(imp['cov'], 0.89)]['ir_symp_<12m'])} / {mr(imp[(imp.model == m) & (imp.src == s) & (imp.foi == 1.0) & np.isclose(imp['T'], 0.6) & np.isclose(imp['cov'], 0.89)]['ir_symp_<2y'])}" for s in SRC))
L += ['', 'MAX FEASIBLE TAKE (cov 0.89) and BEST CASE <2y SYMPTOMATIC VE (highest feasible take, no booster), FOI x0.7 / x1']
best = {}
for m in MODELS:
    for s in SRC:
        g = imp[(imp.model == m) & (imp.src == s) & np.isclose(imp['cov'], 0.89)]
        for f in (0.7, 1.0): best[(m, s, f)] = g[g.foi == f].sort_values('T').groupby('seed').tail(1)['ir_symp_<2y']
        L.append(f"{m:9s} {s:12s} max take {sorted(g.groupby('seed')['T'].max().round(2).tolist())}  x0.7 {mr(best[(m, s, 0.7)])}  x1 {mr(best[(m, s, 1.0)])}")
L += ['', 'BOOSTER 9mo, primary 0.89, take 0.6: <2y SYMPTOMATIC VE none -> blind, and blind increment; primary 0.664 blind increment']
inc = {}
for m in MODELS:
    for s in SRC:
        o = []
        for cov in (0.664, 0.89):
            g = b[(b.model == m) & (b.src == s) & (b.timing == '9mo') & np.isclose(b['cov'], cov)]; no = g[g.scen == 'none'].set_index('seed')['ir_symp_<2y']; bl = g[g.scen == 'blind'].set_index('seed')['ir_symp_<2y']
            inc[(cov, m, s)] = bl - no; o.append(f'cov {cov}: none {mr(no)} -> blind {mr(bl)} (+{mr(bl - no)})')
        L.append(f'{m:9s} {s:12s} ' + ' | '.join(o))
L += ['', 'BOOSTER RULE ORDER (9mo, primary 0.664, median <2y symptomatic VE)']
for m in MODELS:
    for s in SRC:
        g = b[(b.model == m) & (b.src == s) & (b.timing == '9mo') & np.isclose(b['cov'], 0.664)]; L.append(f"{m:9s} {s:12s} " + ' > '.join(g.groupby('scen')['ir_symp_<2y'].median().sort_values(ascending=False).index))
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
col = dict(zip(SRC, ['C0', 'C3', 'C2'])); off = dict(zip(SRC, [-0.2, 0, 0.2])); fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for s in SRC:
    for i, m in enumerate(MODELS):
        v = imp[(imp.model == m) & (imp.src == s) & (imp.foi == 1.0) & np.isclose(imp['T'], 0.6) & np.isclose(imp['cov'], 0.89)].groupby('seed')['ir_symp_<12m'].first()
        ax[0].scatter([i + off[s]] * len(v), 100 * v, color=col[s], s=22, label=s if i == 0 else None)
        v = best[(m, s, 1.0)]; ax[1].scatter([i + off[s]] * len(v), 100 * v, color=col[s], s=22)
        v = inc[(0.664, m, s)]; ax[2].scatter([i + off[s]] * len(v), 100 * v, color=col[s], s=22)
ax[0].axhspan(25, 47, color='k', alpha=0.12); ax[0].axhline(37, color='k', lw=0.8); ax[1].axhline(75, color='k', ls=':')
for a, t, yl in zip(ax, ['<12 m symptomatic VE, no booster, take 0.6, cov 0.89 (band: ITS 37%, 25-47)', 'Best case <2y symptomatic VE (highest feasible take, FOI x1)', 'Blind 9-mo booster increment, <2y, primary 0.664'], ['VE (%)', 'VE (%)', 'points']):
    a.set_xticks(range(4)); a.set_xticklabels(MODELS); a.set_title(t, fontsize=8.5); a.set_ylabel(yl)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(HERE / 'figures/its_anchor_impact.png', dpi=130)
