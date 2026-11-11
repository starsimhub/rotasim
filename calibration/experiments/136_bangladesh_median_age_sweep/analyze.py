"""Exp 136: <2y symptomatic VE and booster increment against the model's median age (months) of first infection, Bangladesh (coverage 1.0, MCV1 0.96), natural history fixed (FOI multiplier varied)."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
ROLL = {'<2y': [0, 1, 2], '6-23m': [1, 2], '<12m': [0, 1]}
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
REF = {(r['grp'], r['seed'], r['foi'], r['timing']): r for r in RAW if r['kind'] == 'ref'}
neg = lambda r: min(min(r['ir_all']), min(r['ir_symp'])) < 0
BAD = {k for k, r in REF.items() if neg(r)}; BADRUN = {(r['grp'], r['seed'], r['foi'], r['timing']) for r in RAW if r['kind'] == 'boost' and not r.get('infeasible') and neg(r)}
def ve(r, ref, oc, k):
    ir, iru, pct = np.array(r[oc]), np.array(ref[oc]), np.array(r['pct']); idx = ROLL[k]; w = pct[idx] / pct[idx].sum()
    return 1 - float(w @ ir[idx]) / float(w @ iru[idx])
rows = []
for r in RAW:
    k = (r['grp'], r['seed'], r['foi'], r['timing'])
    if r['kind'] != 'boost' or r.get('infeasible') or k in BAD or k in BADRUN: continue
    ref = REF[k]; d = dict(grp=r['grp'], seed=r['seed'], foi=r['foi'], timing=r['timing'], cov=r['cov'], T=r['T'], scen=r['scen'], med_first=ref['med_first'], med_symp=ref['med_symp'], med_all=ref['med_all'])
    for oc in ('ir_all', 'ir_symp'):
        for kk in ROLL: d[f'{oc}_{kk}'] = 100 * ve(r, ref, oc, kk)
    rows.append(d)
df = pd.DataFrame(rows); df.to_csv(HERE / 'outputs/median_age_sweep_ve.csv', index=False)
GRP = {'hasso_shape|agebinned': ('Hasso agebinned', 'C1'), 'hasso_shape|infnum': ('Hasso infnum (unconverged)', 'C3'), 'cohort_bd|age_binned': ('cohort age_binned', 'C0'), 'cohort_bd|infnum': ('cohort infnum', 'C2')}
oc = 'ir_symp_<2y'; L = [f'dropped (negative incidence): ref {sorted(BAD)}; vaccinated runs {len(BADRUN)}', '', 'FOI multiplier -> median age (months) of first infection / all infections / symptomatic cases (unvaccinated, per seed)']
for (g, sd), _ in sorted({(k[0], k[1]): 1 for k in REF}.items()):
    L.append(f'{g} seed {sd}: ' + '; '.join(f"x{f}: {REF[(g, sd, f, '6mo')]['med_first']:.1f}/{REF[(g, sd, f, '6mo')]['med_all']:.1f}/{REF[(g, sd, f, '6mo')]['med_symp']:.1f}" for f in sorted({k[2] for k in REF})))
def get(g, sd, T, cov, timing, scen):
    d = df[(df.grp == g) & (df.seed == sd) & np.isclose(df['T'], T) & np.isclose(df['cov'], cov) & (df.timing == timing) & (df.scen == scen)].sort_values('foi'); return d
for cov in (1.0,):
    for T in (0.65, 0.7, 0.8):
        L += ['', f'=== coverage {cov}, take {T}: <2y symptomatic VE (none / blind9 / increment9 / increment6) by median age of first infection']
        for g, (lab, _) in GRP.items():
            for sd in sorted(df[df.grp == g].seed.unique()):
                n, b9, b6, n6 = get(g, sd, T, cov, '9mo', 'none'), get(g, sd, T, cov, '9mo', 'blind'), get(g, sd, T, cov, '6mo', 'blind'), get(g, sd, T, cov, '6mo', 'none')
                L.append(f'{lab} seed {sd}: ' + '; '.join(f"{a:.1f}m: {x:.1f}/{y:.1f}/+{y - x:.1f}/+{z - w:.1f}" for a, x, y, z, w in zip(n.med_first, n[oc], b9[oc], b6[oc], n6[oc])))
(HERE / 'outputs/analysis.txt').write_text('\n'.join(L))
df2 = df
for cov in (1.0,):
    fig, ax = plt.subplots(3, 3, figsize=(15, 12), sharex=True)
    for j in range(2): ax[j, 1].sharey(ax[j, 0])
    for j, T in enumerate((0.65, 0.7, 0.8)):
        for g, (lab, c) in GRP.items():
            for k, sd in enumerate(sorted(df2[df2.grp == g].seed.unique())):
                kw = dict(color=c, alpha=0.85 if k == 0 else 0.45, lw=1.3)
                x1 = REF[(g, sd, 1.0, '9mo')]['med_first']
                if np.isfinite(x1):
                    for a_ in ax[j]: a_.axvline(x1, color=c, ls='--', lw=1.0, alpha=0.7)
                n, b9, b6, n6 = (get(g, sd, T, cov, t, s) for t, s in (('9mo', 'none'), ('9mo', 'blind'), ('6mo', 'blind'), ('6mo', 'none')))
                n, b9, b6, n6 = (x[x.index.isin(df2.index)] for x in (n, b9, b6, n6))
                ax[j, 0].plot(n.med_first, n[oc], marker='o', ms=3, label=lab if (j == 0 and k == 0) else None, **kw); ax[j, 1].plot(b9.med_first, b9[oc], marker='s', ms=3, **kw)
                ax[j, 2].plot(b9.med_first, b9[oc].values - n[oc].values, marker='s', ms=3, **kw); ax[j, 2].plot(b6.med_first, b6[oc].values - n6[oc].values, ls='--', **kw)
        ax[j, 0].set_title(f'No booster, course take {T}', fontsize=9); ax[j, 1].set_title(f'Blind 9-mo booster, take {T}', fontsize=9); ax[j, 2].set_title(f'Increment = middle minus left: 9 mo solid, 6 mo dashed (take {T})', fontsize=9)
        ax[j, 0].set_ylabel('<2y symptomatic VE (%)'); ax[j, 1].set_ylabel('<2y symptomatic VE (%), same axis as left'); ax[j, 2].set_ylabel('increment (points)')
        for a in ax[j]: a.grid(alpha=0.25)
    for a in ax[-1]: a.set_xlabel('median age of first infection in the unvaccinated model (months)')
    ax[0, 0].legend(fontsize=8); fig.text(0.5, 0.005, 'Each point is one FOI multiplier (x0.25 to x4) on that fit, natural history fixed; vertical dashed lines = each fit own median age of first infection (FOI x1), colour = group', ha='center', fontsize=8)
    fig.suptitle(f'Bangladesh, primary coverage {cov} (trial setting), booster take 0.85, MCV1 0.96', fontsize=10); plt.tight_layout(rect=(0, 0.02, 1, 1)); plt.savefig(HERE / f'figures/median_age_sweep_cov{int(round(cov * 100))}.png', dpi=130); plt.close()

# matched-median-age comparison: interpolate each seed's curve (log-linear in age) at fixed median ages of first infection
oc = 'ir_symp_<2y'; MA = [4, 6, 8, 12, 16, 20]; L2 = ['MATCHED MEDIAN AGE OF FIRST INFECTION: <2y symptomatic VE, interpolated per seed, mean [min,max] over seeds; range of x covered by the seed required']
for cov in (1.0,):
    for T in (0.65, 0.7, 0.8):
        L2 += ['', f'--- coverage {cov}, take {T}: columns = median age (months): no-booster VE | blind 9-mo increment | blind 6-mo increment']
        for g, (lab, _) in GRP.items():
            res = {a: [] for a in MA}
            for sd in sorted(df2[df2.grp == g].seed.unique()):
                n, b9, b6, n6 = (get(g, sd, T, cov, t, s).dropna(subset=['med_first']).sort_values('med_first') for t, s in (('9mo', 'none'), ('9mo', 'blind'), ('6mo', 'blind'), ('6mo', 'none')))
                x = n.med_first.values
                if len(x) < 3: continue
                f = lambda col, d: np.interp(np.log(MA), np.log(d.med_first.values), d[col].values)
                for i, a in enumerate(MA):
                    if x.min() <= a <= x.max(): res[a].append((f(oc, n)[i], f(oc, b9)[i] - f(oc, n)[i], f(oc, b6)[i] - f(oc, n6)[i]))
            L2.append(lab)
            for a in MA:
                if res[a]:
                    v = np.array(res[a]); L2.append(f'   {a:2d} m (n={len(v)}): VE {v[:, 0].mean():5.1f} [{v[:, 0].min():.1f},{v[:, 0].max():.1f}] | inc9 {v[:, 1].mean():5.1f} [{v[:, 1].min():.1f},{v[:, 1].max():.1f}] | inc6 {v[:, 2].mean():5.1f} [{v[:, 2].min():.1f},{v[:, 2].max():.1f}]')
(HERE / 'outputs/matched_age.txt').write_text('\n'.join(L2)); print('\n'.join(L2))
