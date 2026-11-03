"""Exp 117: Malawi impact and booster on the exp116 wide-base_beta ridges, by fixed order-2 symptom multiplier; compared with the exp103/106 (exp101-ridge) Malawi results."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
ROLL = {'<2y': [0, 1, 2], '6-23m': [1, 2], '<12m': [0, 1]}
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
REF = {(r['grp'], r['seed'], r['foi'], r['timing']): r for r in RAW if r['kind'] == 'ref'}
def ve(r, ref, oc, k):
    ir, iru, pct = np.array(r[oc]), np.array(ref[oc]), np.array(r['pct']); idx = ROLL[k]; w = pct[idx] / pct[idx].sum()
    return 1 - float(w @ ir[idx]) / float(w @ iru[idx])
rows = []
for r in RAW:
    if r['kind'] == 'ref' or r.get('infeasible'): continue
    ref = REF[(r['grp'], r['seed'], r['foi'], r['timing'])]
    d = dict(kind=r['kind'], grp=r['grp'], r2=r['r2'], seed=r['seed'], foi=r['foi'], timing=r['timing'], cov=r['cov'], T=r['T'], scen=r['scen'])
    for oc in ('ir_all', 'ir_symp'):
        for k in ROLL: d[f'{oc}_{k}'] = ve(r, ref, oc, k)
    rows.append(d)
df = pd.DataFrame(rows); df.to_csv(HERE / 'outputs/ve_results.csv', index=False)
R2S = sorted(df.r2.unique()); pc = lambda x: f'{100 * x:.0f}'
def mr(s): return f'{100 * s.median():.1f} [{100 * s.min():.1f}, {100 * s.max():.1f}]'
L = ['NO-BOOSTER <2y SYMPTOMATIC VE (%), take 0.6, FOI x1, 6mo layout; median [min,max] over 3 seeds', '']
imp = df[(df.kind == 'impact') & (df.foi == 1.0) & np.isclose(df['T'], 0.6)]
for cov in (0.664, 0.89):
    for r2 in R2S: L.append(f'cov {cov} r2={r2:4.2f}: <2y symp {mr(imp[(imp.r2 == r2) & np.isclose(imp["cov"], cov)]["ir_symp_<2y"])}   <12m symp {mr(imp[(imp.r2 == r2) & np.isclose(imp["cov"], cov)]["ir_symp_<12m"])}   6-23m all-inf {mr(imp[(imp.r2 == r2) & np.isclose(imp["cov"], cov)]["ir_all_6-23m"])}')
L += ['', 'FEASIBLE MAXIMUM COURSE TAKE (highest swept take that is feasible) and best-case <2y symptomatic VE (cov 0.89, FOI x0.7 / x1, at that take), by r2']
allimp = df[df.kind == 'impact']
for r2 in R2S:
    s = allimp[allimp.r2 == r2]; tmax = s.groupby('seed')['T'].max()
    best = {f: s[(s.foi == f) & np.isclose(s['cov'], 0.89)].sort_values('T').groupby('seed').tail(1)['ir_symp_<2y'] for f in (0.7, 1.0)}
    L.append(f'r2={r2:4.2f}: max feasible take per seed {sorted(tmax.round(2).tolist())}  best <2y VE FOI x0.7 {mr(best[0.7])}  FOI x1 {mr(best[1.0])}')
L += ['', 'BOOSTER (take 0.85, take 0.6 primary), 6-23m ALL-INFECTION VE (%) and increment over no booster, by rule; median [min,max] over 3 seeds']
b = df[df.kind == 'boost']
for timing in ('9mo', '6mo'):
    for cov in (0.664, 0.89):
        for r2 in R2S:
            sub = b[(b.timing == timing) & np.isclose(b['cov'], cov) & (b.r2 == r2)]; no = sub[sub.scen == 'none'].set_index('seed')['ir_all_6-23m']
            L.append(f'{timing} primary {cov} r2={r2:4.2f}: no booster {mr(no)}  ' + '  '.join(f'{s} +{mr(sub[sub.scen == s].set_index("seed")["ir_all_6-23m"] - no)}' for s in ('primcov', 'blind', 'anydose', 'series')))
L += ['', 'BOOSTER <2y SYMPTOMATIC VE (%), 9mo, by rule']
for cov in (0.664, 0.89):
    for r2 in R2S:
        sub = b[(b.timing == '9mo') & np.isclose(b['cov'], cov) & (b.r2 == r2)]
        L.append(f'primary {cov} r2={r2:4.2f}: ' + '  '.join(f'{s} {mr(sub[sub.scen == s]["ir_symp_<2y"])}' for s in ('none', 'primcov', 'blind', 'anydose', 'series')))
# old exp101-ridge Malawi for comparison (exp103 impact + exp106 booster)
R103 = [json.loads(l) for l in open(EXPS / '103_population_impact_booster_maternal_ridges/outputs/raw_results.jsonl')]
R106 = [json.loads(l) for l in open(EXPS / '106_history_dependent_booster/outputs/raw_malawi.jsonl')]
ref103 = {(r['seed'], r['foi'], r['timing']): r for r in R103 if r['site'] == 'malawi' and r['kind'] == 'ref'}
old = {}
for r in R103:
    if r['site'] == 'malawi' and r['kind'] == 'impact' and not r.get('infeasible') and r['foi'] == 1.0 and abs(r['T'] - 0.6) < 1e-9 and abs(r['cov'] - 0.89) < 1e-9:
        rf = ref103[(r['seed'], 1.0, r['timing'])]; old[r['seed']] = ve(r, dict(rf, pct=r['pct']), 'ir_symp', '<2y')
L += ['', f'OLD exp101-ridge Malawi (exp103, take 0.6, cov 0.89, FOI x1) <2y symptomatic VE per seed (%): ' + str({k: round(100 * v, 1) for k, v in old.items()})]
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L)); print('\n'.join(L))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4)); cm = plt.cm.viridis
for a, oc, tt in [(ax[0], 'ir_symp_<2y', '<2y symptomatic VE, no booster')]:
    for i, r2 in enumerate(R2S):
        s = allimp[(allimp.r2 == r2) & (allimp.foi == 1.0) & np.isclose(allimp['cov'], 0.89)].groupby('T')[oc].median()
        a.plot(100 * s.index, 100 * s.values, color=cm(i / 4), marker='o', ms=3, label=f'r2={r2}')
    a.set_xlabel('course take (%)'); a.set_ylabel('VE (%)'); a.set_title(tt + ' (cov 0.89, FOI x1)'); a.axhline(75, color='k', ls=':'); a.legend(fontsize=7)
for a, oc in ((ax[1], 'ir_symp_<2y'), (ax[2], 'ir_all_6-23m')):
    for i, r2 in enumerate(R2S):
        sub = b[(b.timing == '9mo') & np.isclose(b['cov'], 0.664) & (b.r2 == r2)]
        v = [100 * sub[sub.scen == s][oc].median() for s in ('none', 'series', 'anydose', 'blind')]
        a.plot(range(4), v, color=cm(i / 4), marker='o', label=f'r2={r2}')
    a.set_xticks(range(4)); a.set_xticklabels(['no booster', 'full series', 'any dose', 'blind']); a.set_ylabel('VE (%)')
    a.set_title(('<2y symptomatic' if oc == 'ir_symp_<2y' else '6-23m all-infection') + ' VE, 9mo booster, primary 0.664, MCV1 0.89', fontsize=9)
plt.tight_layout(); plt.savefig(HERE / 'figures/malawi_wide_beta_ridges.png', dpi=130)
