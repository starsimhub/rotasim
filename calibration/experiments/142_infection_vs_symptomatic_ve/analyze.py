"""Exp 142: infection vs symptomatic VE (<2 y) after introduction, and the simulated age distribution of infections before and 5 y after introduction."""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
RAW = [json.loads(l) for l in open(HERE / 'outputs/raw_results.jsonl')]
UNV = {(r['site'], r['grp'], r['seed']): r for r in RAW if r['scen'] == 'unvax'}
SITE = ['malawi', 'bangladesh', 'india']; SL = dict(malawi='Malawi', bangladesh='Bangladesh', india='India')
FAM = lambda g: 'Hasso-curve fits' if g.startswith('hasso') else 'cohort / surveillance fits'; FC = {'cohort / surveillance fits': 'C0', 'Hasso-curve fits': 'C1'}
LT2 = lambda lab: lab not in ('24-35m', '36m+')


def cnt(b, k): return np.array(b['n']) * np.array(b[k])           # infections (or symptomatic cases) per day by bin


def lt2(b, k): m = np.array([LT2(l) for l in b['labels']]); return cnt(b, k)[m].sum() / np.array(b['n'])[m].sum()


def ve_series(r, k): u = lt2(UNV[(r['site'], r['grp'], r['seed'])]['pre'], k); return np.array([100 * (1 - lt2(b, k) / u) for b in r['post']])


recs = [r for r in RAW if r['scen'] != 'unvax' and not r.get('infeasible')]
T5 = RAW[0] and recs[0]['t_years'].index(5.0)
rows = []
for r in recs:
    vi, vs = ve_series(r, 'inf'), ve_series(r, 'symp')
    rows.append(dict(site=r['site'], grp=r['grp'], fam=FAM(r['grp']), seed=r['seed'], tmode=r['tmode'], scen=r['scen'], T=r['T'], ve_inf_5y=vi[T5], ve_symp_5y=vs[T5], ve_inf_1y=vi[1], ve_symp_1y=vs[1],
                     ratio_5y=(1 - vs[T5] / 100) / (1 - vi[T5] / 100)))
D = pd.DataFrame(rows); D.to_csv(HERE / 'outputs/infection_vs_symptomatic_ve.csv', index=False)

# ---- Figure 1: time course (common take 0.7) ----
fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
for i, sc in enumerate(('primary', 'boost')):
    for j, s in enumerate(SITE):
        a = ax[i, j]; rr = [r for r in recs if r['site'] == s and r['tmode'] == 'common' and r['scen'] == sc]
        for k, ls in (('inf', '--'), ('symp', '-')):
            S_ = np.array([ve_series(r, k) for r in rr]); t = rr[0]['t_years']
            for r, y in zip(rr, S_): a.plot(t, y, ls, color=FC[FAM(r['grp'])], alpha=0.25, lw=0.8)
            a.plot(t, np.median(S_, 0), ls, color='k', lw=2.2, label=f"{'all infection' if k == 'inf' else 'symptomatic'} (median of {len(rr)} fits)")
        a.axvline(5, color='grey', lw=0.7, ls=':'); a.set_title(f"{SL[s]}, {'primary series only' if sc == 'primary' else 'primary + blind 9-month booster'}", fontsize=10); a.grid(alpha=0.25)
        if i == 1: a.set_xlabel('years since introduction')
        if j == 0: a.set_ylabel('<2 y VE vs unvaccinated (%)')
        if i == 0 and j == 0: a.legend(fontsize=8, loc='lower right')
fig.suptitle('Reduction in all-infection incidence (dashed) vs symptomatic incidence (solid), <2 y, after introduction. Course take 0.7, coverage 0.85, FOI constant.\nThin lines: blue cohort/surveillance fits, orange Hasso fits.', fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.93)); plt.savefig(HERE / 'figures/ve_infection_vs_symptomatic_time.png', dpi=130); plt.close()

# ---- Figure 2: year-5 scatter ----
fig, ax = plt.subplots(2, 3, figsize=(15, 8.5)); MKR = dict(malawi='o', bangladesh='s', india='^')
for i, tm in enumerate(('common', 'fitted')):
    for j, sc in enumerate(('primary', 'boost')):
        a = ax[i, j]; d = D[(D.tmode == tm) & (D.scen == sc)]
        for s in SITE: q = d[d.site == s]; a.scatter(q.ve_inf_5y, q.ve_symp_5y, marker=MKR[s], c=[FC[f] for f in q.fam], s=40, alpha=0.8, label=SL[s])
        a.plot([0, 100], [0, 100], 'k:', lw=0.8); a.set_xlim(0, 100); a.set_ylim(0, 100); a.set_xlabel('all-infection VE, <2 y, year 5 (%)'); a.set_ylabel('symptomatic VE (%)'); a.grid(alpha=0.25)
        a.set_title(f"{'common take 0.7' if tm == 'common' else 'fitted take'}, {'primary only' if sc == 'primary' else 'with booster'}", fontsize=10)
        if i == 0 and j == 0: a.legend(fontsize=8)
    a = ax[i, 2]; d = D[(D.tmode == tm)]
    for k, (s, sc) in enumerate([(s, sc) for s in SITE for sc in ('primary', 'boost')]):
        q = d[(d.site == s) & (d.scen == sc)]; a.scatter(np.full(len(q), k) + np.random.default_rng(0).uniform(-0.15, 0.15, len(q)), q.ratio_5y, c=[FC[f] for f in q.fam], marker=MKR[s], s=30, alpha=0.8)
    a.set_xticks(range(6)); a.set_xticklabels([f"{SL[s]}\n{'prim' if sc == 'primary' else 'boost'}" for s in SITE for sc in ('primary', 'boost')], fontsize=8)
    a.axhline(1, color='k', ls=':', lw=0.8); a.set_ylabel('(1 - symptomatic VE) / (1 - infection VE)'); a.set_title('residual symptomatic risk relative to infection risk', fontsize=10); a.grid(alpha=0.25)
fig.suptitle('Year 5 after introduction. Above the diagonal = symptomatic VE exceeds infection VE (the model has no symptom-blocking). Blue: cohort/surveillance fits; orange: Hasso fits.', fontsize=9)
plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig(HERE / 'figures/ve_infection_vs_symptomatic_year5.png', dpi=130); plt.close()

# ---- Figure 3: age distribution of infections, before vs 5 y after ----
def dist(b):
    c = cnt(b, 'inf'); return dict(zip(b['labels'], c / c.sum()))


ORDER = ['0-6wk', '6-10wk', '10-26.1wk', '6-9m', '9-11m', '12-23m', '24-35m', '36m+']
def distg(b, grp_labels):
    d = dist(b); return np.array([d.get(l, 0.0) for l in grp_labels])
CAN = ['<6m', '6-8m', '9-11m', '12-23m', '24-35m']
def canon(b):
    d = dist(b); fine = sum(v for l, v in d.items() if l in ('0-6wk', '6-10wk', '10-26.1wk', '10-14wk', '14-26.1wk', '0-6wk') or (l.endswith('wk') and l not in ('',)))
    v = np.array([fine, d.get('6-9m', 0), d.get('9-11m', 0), d.get('12-23m', 0), d.get('24-35m', 0), d.get('36m+', 0)]); return np.append(v[:5] / v[:5].sum(), v[5])   # first 5: share of infections in <36 m; last: 36m+ share of all
fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharey='row'); L = []
for i, sc in enumerate(('primary', 'boost')):
    for j, s in enumerate(SITE):
        a = ax[i, j]; rr = [r for r in recs if r['site'] == s and r['tmode'] == 'common' and r['scen'] == sc]
        pre = np.array([canon(UNV[(r['site'], r['grp'], r['seed'])]['pre']) for r in rr]); post = np.array([canon(r['post'][T5]) for r in rr]); a.text(0.98, 0.97, f'36m+ share of all infections:\nbefore {100 * np.median(pre[:, 5]):.0f}%, year 5 {100 * np.median(post[:, 5]):.0f}%', transform=a.transAxes, ha='right', va='top', fontsize=8)
        x = np.arange(len(CAN)); w = 0.38
        for off, arr, col, lab in ((-w / 2, pre[:, :5], 'grey', 'before introduction'), (w / 2, post[:, :5], 'C3' if sc == 'boost' else 'C2', 'year 5 after')):
            a.bar(x + off, 100 * np.median(arr, 0), w, color=col, alpha=0.8, label=lab); a.errorbar(x + off, 100 * np.median(arr, 0), yerr=[100 * (np.median(arr, 0) - arr.min(0)), 100 * (arr.max(0) - np.median(arr, 0))], fmt='none', ecolor='k', lw=0.8, capsize=2)
        a.set_xticks(x); a.set_xticklabels(CAN, fontsize=8); a.set_title(f"{SL[s]}, {'primary only' if sc == 'primary' else 'primary + blind 9-month booster'}", fontsize=10); a.grid(alpha=0.25, axis='y')
        if j == 0: a.set_ylabel('% of infections in children <36 m')
        if i == 0 and j == 0: a.legend(fontsize=8, loc='center right')
        u5 = lambda arr: arr[:, :5].sum(1) / arr[:, :5].sum(1)
        pre_u5 = 100 * pre[:, :4].sum(1); post_u5 = 100 * post[:, :4].sum(1)
        L.append(f"{SL[s]} {sc}: share of infections in <36 m that are in <24 m (median [min-max]): before {np.median(pre_u5):.1f} [{pre_u5.min():.1f}-{pre_u5.max():.1f}], year 5 {np.median(post_u5):.1f} [{post_u5.min():.1f}-{post_u5.max():.1f}]; "
                 f"share of <12 m infections among <24 m: before {np.median(100 * pre[:, :3].sum(1) / pre[:, :4].sum(1)):.1f}, year 5 {np.median(100 * post[:, :3].sum(1) / post[:, :4].sum(1)):.1f}; share 36m+ of all infections: before {100 * np.median(pre[:, 5]):.1f}, year 5 {100 * np.median(post[:, 5]):.1f}")
fig.suptitle('Simulated age distribution of infections before introduction and 5 years after (course take 0.7, coverage 0.85, constant FOI). Bars: median over fits; whiskers: min-max.', fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig(HERE / 'figures/infection_age_distribution_before_after.png', dpi=130); plt.close()

# ---- tables ----
Lt = ['=== year-5 <2 y VE (%), median [min-max] over fits ===']
for tm in ('common', 'fitted'):
    for sc in ('primary', 'boost'):
        for s in SITE:
            q = D[(D.tmode == tm) & (D.scen == sc) & (D.site == s)]
            f = lambda c: f"{q[c].median():.1f} [{q[c].min():.1f}-{q[c].max():.1f}]"
            Lt.append(f"{tm:7s} {sc:7s} {SL[s]:10s} n={len(q):2d}  infection {f('ve_inf_5y')} | symptomatic {f('ve_symp_5y')} | residual-risk ratio {q.ratio_5y.median():.2f} [{q.ratio_5y.min():.2f}-{q.ratio_5y.max():.2f}] | year 1: inf {q.ve_inf_1y.median():.1f} symp {q.ve_symp_1y.median():.1f}")
Lt += ['', '=== age distribution of infections (common take) ==='] + L
(HERE / 'outputs/analysis.txt').write_text('\n'.join(Lt)); print('\n'.join(Lt))
