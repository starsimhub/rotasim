"""Exp 103 analysis: VE tables vs the old-mechanism results (exp98, exp84/87) and figures."""
import json, sys, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; EXPS = HERE.parent
sys.path.insert(0, str(HERE))
BINS = ['<6m', '6-11m', '12-23m', '24-35m', '36m+']
ROLL = {'<2y': [0, 1, 2], '6-23m': [1, 2]}
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
REF = {(r['site'], r['seed'], r['foi'], r['timing']): r for r in RAW if r['kind'] == 'ref'}
SITE_LABEL = {'malawi': 'Malawi (infnum+age)', 'india_tn': 'India TN', 'india_nair': 'India Nair', 'india_chaud': 'India Chaudhary'}


def ve_row(r, ref, outcome):
    ir, iru, pct = np.array(r[outcome]), np.array(ref[outcome]), np.array(r['pct'])
    out = {b: 1 - ir[i] / iru[i] for i, b in enumerate(BINS)}
    for k, idx in ROLL.items():
        w = pct[idx] / pct[idx].sum(); out[k] = 1 - float(w @ ir[idx]) / float(w @ iru[idx])
    w = pct / pct.sum(); out['ALL'] = 1 - float(w @ ir) / float(w @ iru)
    return out


rows = []
for r in RAW:
    if r['kind'] == 'ref' or r.get('infeasible'):
        continue
    ref = REF[(r['site'], r['seed'], r['foi'], r['timing'])]
    for oc in ('ir_all', 'ir_symp'):
        d = dict(kind=r['kind'], site=r['site'], seed=r['seed'], foi=r['foi'], timing=r['timing'], cov=r['cov'], T=r['T'], btake=r['btake'], outcome=oc)
        d.update(ve_row(r, ref, oc)); rows.append(d)
df = pd.DataFrame(rows); df.to_csv(HERE / 'outputs/ve_results.csv', index=False)

# ---------- impact at the realistic point ----------
cols = BINS + ['<2y', '6-23m', 'ALL']
def med_rng(s): return f'{100 * s.median():.0f} [{100 * s.min():.0f}, {100 * s.max():.0f}]'
lines = []
imp = df[(df.kind == 'impact') & (df.foi == 1.0)]
fit_T = {(r['site'], r['seed']): r['T'] for r in RAW if r['kind'] == 'impact'}
lines.append('IMPACT at realistic point (FOI x1), median [min, max] over 6 seeds, VE in %')
for site, cov in (('malawi', 0.89), ('india_tn', 0.664), ('india_nair', 0.664), ('india_chaud', 0.664)):
    for oc in ('ir_symp', 'ir_all'):
        sub = imp[(imp.site == site) & (imp['cov'] == cov) & (imp.outcome == oc)]
        if site == 'malawi':
            sub = sub[np.isclose(sub['T'], 0.6)]
        else:   # India: each seed's own fitted take
            Tfit = {s: [r['T'] for r in RAW if r['kind'] == 'boost' and r['site'] == site and r['seed'] == s][0] for s in sub.seed.unique()}
            sub = sub[np.array([np.isclose(t, Tfit[s]) for t, s in zip(sub["T"], sub.seed)], dtype=bool)]
        lines.append(f'{SITE_LABEL[site]:24s} {oc:8s} cov {cov}: ' + '  '.join(f'{c}: {med_rng(sub[c])}' for c in cols) + f'   (n={len(sub)})')
# ceiling: highest take each fit can reach, highest coverage
lines.append('\nCEILING (highest coverage, highest feasible take): max over seeds of <2y / 6-23m symptomatic VE, FOI x1 and x0.7')
for site, cov in (('malawi', 0.89), ('india_tn', 0.85), ('india_nair', 0.85), ('india_chaud', 0.85)):
    for foi in (1.0, 0.7):
        sub = df[(df.kind == 'impact') & (df.site == site) & (df['cov'] == cov) & (df.foi == foi) & (df.outcome == 'ir_symp')]
        top = sub.sort_values('T').groupby('seed').tail(1)
        lines.append(f'{SITE_LABEL[site]:24s} FOI x{foi}: top feasible take median {top["T"].median():.2f}; <2y {med_rng(top["<2y"])}  6-23m {med_rng(top["6-23m"])}  max {100 * top["<2y"].max():.0f}/{100 * top["6-23m"].max():.0f}')
# ---------- booster ----------
lines.append('\nBOOSTER increment (booster VE - same-layout no-booster VE), FOI x1, pct pts, median [min, max]; all-infection')
bo = df[(df.kind == 'boost') & (df.outcome == 'ir_all')]
base = bo[bo.btake == 0.0].set_index(['site', 'seed', 'timing', 'cov'])
inc_rows = []
for _, r in bo[bo.btake > 0].iterrows():
    b = base.loc[(r.site, r.seed, r.timing, r['cov'])]
    d = dict(site=r.site, seed=r.seed, timing=r.timing, cov=r['cov'], btake=r.btake)
    for c in cols: d[c] = r[c] - b[c]; d['base_' + c] = b[c]; d['boost_' + c] = r[c]
    inc_rows.append(d)
inc = pd.DataFrame(inc_rows); inc.to_csv(HERE / 'outputs/booster_increment.csv', index=False)
for site in SITE_LABEL:
    for timing in ('6mo', '9mo'):
        for cov in ([0.664, 0.89] if site == 'malawi' else [0.664]):
            sub = inc[(inc.site == site) & (inc.timing == timing) & (np.isclose(inc['cov'], cov)) & np.isclose(inc.btake, 0.85)]
            lines.append(f'{SITE_LABEL[site]:24s} {timing} cov {cov} btake .85: no-booster 6-23m {med_rng(sub["base_6-23m"])}  +booster {med_rng(sub["boost_6-23m"])}  '
                         f'increment 6-23m {100 * sub["6-23m"].median():.1f} [{100 * sub["6-23m"].min():.1f}, {100 * sub["6-23m"].max():.1f}], <2y {100 * sub["<2y"].median():.1f}, ALL {100 * sub["ALL"].median():.1f}')
# ---------- Malawi by cluster ----------
mal = {json.loads(l)['seed']: json.loads(l) for l in open(EXPS / '101_malawi_maternal_vaccine_interaction/outputs/seed_runs_infage_ve_m043.jsonl')}
lines.append('\nMALAWI by cohort-VE cluster (T=0.6, cov 0.89, FOI x1): symptomatic <2y VE')
sub = imp[(imp.site == 'malawi') & (imp['cov'] == 0.89) & np.isclose(imp['T'], 0.6) & (imp.outcome == 'ir_symp')]
for s, g in sub.groupby('seed'):
    lines.append(f'  seed {s}: cohort VE {mal[s]["ve"]:.2f}  order mult {np.round(mal[s]["order_mult"], 2).tolist()}  pop <2y {100 * g["<2y"].iloc[0]:.1f}  6-11m {100 * g["6-11m"].iloc[0]:.1f}  12-23m {100 * g["12-23m"].iloc[0]:.1f}')
open(HERE / 'outputs/analysis.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))

# ---------- required take for 75% (India, FOI x1) and old-mechanism comparison ----------
lines2 = ['\nREQUIRED take for 75% symptomatic VE (6-23m), FOI x1: smallest swept take reaching 0.75 per seed (median; NA = not reached)']
for site in ('india_tn', 'india_nair', 'india_chaud', 'malawi'):
    for cov in ([0.85, 0.664] if site != 'malawi' else [0.89, 0.85]):
        res = []
        for s, g in df[(df.kind == 'impact') & (df.site == site) & (df.foi == 1.0) & np.isclose(df['cov'], cov) & (df.outcome == 'ir_symp')].groupby('seed'):
            ok = g[g['6-23m'] >= 0.75].sort_values('T')
            res.append(ok['T'].iloc[0] if len(ok) else np.nan)
        lines2.append(f'{SITE_LABEL[site]:24s} cov {cov}: ' + str(np.round(res, 2).tolist()))
old = pd.read_csv(EXPS / '84_india_impact_under_exp83_ridge/outputs/booster_results.csv'), pd.read_csv(EXPS / '87_india_impact_under_exp85_ridge/outputs/booster_results.csv')
oldnb = pd.read_csv(EXPS / '84_india_impact_under_exp83_ridge/outputs/noboost_reference.csv'), pd.read_csv(EXPS / '87_india_impact_under_exp85_ridge/outputs/noboost_reference.csv')
OLD_INC = {}
for lab, b, nb in zip(('india_tn', 'india_nair'), old, oldnb):
    sel = lambda d, **kw: d[(d.age_bin == '6-23m (pop-weighted)') & np.isclose(d.coverage, 0.664) & (d.timing == '6mo' if 'timing' in d else True)]
    nbm = nb[(nb.age_bin == '6-23m (pop-weighted)') & np.isclose(nb.coverage, 0.664)].pop_impact_ve.median()
    bb = b[(b.age_bin == '6-23m (pop-weighted)') & np.isclose(b.coverage, 0.664) & (b.timing == '6mo')].groupby('booster_take').pop_impact_ve.median()
    OLD_INC[lab] = ((bb - nbm) * 100, nbm * 100)
    lines2.append(f'OLD {lab} (exp84/87, take 0.6 per dose): no-booster 6-23m {100 * nbm:.1f}, increment by booster take ' + str({k: round(v, 1) for k, v in OLD_INC[lab][0].items()}))
open(HERE / 'outputs/analysis.txt', 'a').write('\n'.join(lines2)); print('\n'.join(lines2))

# ---------- figures ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
cols_site = {'india_tn': 'C0', 'india_nair': 'C1', 'india_chaud': 'C2'}
g = df[(df.kind == 'impact') & (df.foi == 1.0) & (df.outcome == 'ir_symp')]
for s, gg in g[(g.site == 'malawi') & np.isclose(g['cov'], 0.89)].groupby('seed'):
    gg = gg.sort_values('T'); ax[0].plot(gg['T'], 100 * gg['<2y'], color='C3', alpha=.5)
ax[0].plot([], [], color='C3', label='new mechanism (infnum+age), 6 seeds')
oldm = [json.loads(l) for l in open(EXPS / '98_malawi_population_impact/outputs/raw_results.jsonl')]
refo = {(d['seed'], d['foi_scale']): d for d in oldm if d['model'] == 'infnum' and d['coverage'] == 0.0}
byT = {}
for d in oldm:
    if d['model'] == 'infnum' and d['coverage'] == 0.89 and d['foi_scale'] == 1.0:
        rf = refo[(d['seed'], 1.0)]; n = np.array(d['n'])[[0, 1, 2]]; w = n / n.sum()
        byT.setdefault(d['take'], []).append(1 - float(w @ np.array(d['ir_symp'])[[0, 1, 2]]) / float(w @ np.array(rf['ir_symp'])[[0, 1, 2]]))
ax[0].plot(sorted(byT), [100 * np.median(byT[k]) for k in sorted(byT)], 'k--', label='old mechanism (exp98 infnum, per-dose take), median')
ax[0].axhline(75, color='gray', lw=.8); ax[0].axvline(0.78, color='C3', ls=':', lw=1); ax[0].text(0.79, 50, 'course take >~0.78\ninfeasible (m=0.43)', fontsize=7, color='C3')
ax[0].set_xlabel('course take (old: per-dose take)'); ax[0].set_ylabel('<2y symptomatic VE (%)'); ax[0].set_title('Malawi, coverage 0.89, FOI x1', fontsize=10); ax[0].legend(fontsize=7, loc='lower right')
for site, c in cols_site.items():
    gg = g[(g.site == site) & np.isclose(g['cov'], 0.664)]
    for s, g3 in gg.groupby('seed'):
        g3 = g3.sort_values('T'); ax[1].plot(g3['T'], 100 * g3['6-23m'], color=c, alpha=.35)
    ax[1].plot([], [], color=c, label=SITE_LABEL[site])
    fitT = [r['T'] for r in RAW if r['kind'] == 'boost' and r['site'] == site and r['btake'] == 0.0 and r['cov'] == 0.664 and r['timing'] == '6mo']
    ax[1].axvspan(min(fitT), max(fitT), color=c, alpha=.12)
ax[1].axhline(75, color='gray', lw=.8); ax[1].set_xlabel('course take (shaded: fitted range per site)'); ax[1].set_ylabel('6-23m symptomatic VE (%)')
ax[1].set_title('India, coverage 0.664, FOI x1', fontsize=10); ax[1].legend(fontsize=7)
for site, c in {**cols_site, 'malawi': 'C3'}.items():
    sub = inc[(inc.site == site) & (inc.timing == '6mo') & np.isclose(inc['cov'], 0.664)]
    m = sub.groupby('btake')['6-23m'].median() * 100
    ax[2].plot(m.index, m.values, 'o-', color=c, label=SITE_LABEL[site] + ' (new)')
for lab, c in cols_site.items():
    if lab in OLD_INC: ax[2].plot(OLD_INC[lab][0].index, OLD_INC[lab][0].values, 's--', color=c, alpha=.6, label=lab.replace('india_', 'India ').upper() + ' old (exp84/87)')
ax[2].set_xlabel('booster take'); ax[2].set_ylabel('booster increment, 6-23m all-infection VE (pts)'); ax[2].set_title('Booster at 6 mo, coverage 0.664', fontsize=10); ax[2].legend(fontsize=6)
plt.tight_layout(); plt.savefig(HERE / 'figures/impact_booster_new_vs_old.png', dpi=130)
