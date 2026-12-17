"""Exp 177 analysis: Mexico City booster headroom from the existing raw jsonl files (no new simulation).
Reads outputs/raw_take06_05.jsonl (m=0.43), raw_take06_05_m1.jsonl (m=1), raw_pd1_bt1_m043.jsonl, raw_pd1_bt1_m1.jsonl (per-dose take 1, booster take 1) and anchor_ve_by_take_m*.jsonl.
Writes outputs/mexico_table.csv, outputs/mexico_summary.txt, figures/mexico_headroom.png, figures/mexico_anchor_ceiling.png."""
import json, pathlib, collections
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent; O = H / 'outputs'; (H / 'figures').mkdir(exist_ok=True)
YEARS = list(range(2022, 2051)); IY = {y: i for i, y in enumerate(YEARS)}; TR = ['fast', 'mid', 'slow', 'none']; GOAL = .75


def curves(path):
    inc0 = {}; inc = collections.defaultdict(lambda: collections.defaultdict(dict)); out = {}
    for l in open(path):
        r = json.loads(l)
        if r.get('infeasible'): continue
        k = (r['grp'], r['seed'], r['traj'], r['take'])
        if r['kind'] == 'burnin': inc0[k] = r['inc0']
        elif r['kind'] == 'year': inc[k][r['scen']][r['year']] = r['inc_lt2']
    for k, d in inc.items():
        U = np.array([d['U'][y] for y in YEARS]); P = np.array([d['P'][y] for y in YEARS]); B = np.array([d['B2035'].get(y, np.nan) for y in YEARS]); v = U >= .05 * inc0[k]
        out[k] = dict(P=np.where(v, 1 - P / np.maximum(U, 1e-12), np.nan), B=np.where(v, 1 - B / np.maximum(U, 1e-12), np.nan))
    return out


def first_year(c): return next((y for y, x in zip(YEARS, c) if np.isfinite(x) and x >= GOAL), np.nan)


rows = []
for name, f, m in (('take06_05', 'raw_take06_05.jsonl', 0.43), ('take06_05', 'raw_take06_05_m1.jsonl', 1.0), ('pd1_bt1', 'raw_pd1_bt1_m043.jsonl', 0.43), ('pd1_bt1', 'raw_pd1_bt1_m1.jsonl', 1.0)):
    C = curves(O / f)
    for (g, sd, tj, tk), c in C.items():
        model = g.split('|')[1]; pr = 'noprior' if 'noprior' in g.split('|')[2] else 'prior'
        rows.append(dict(seed=sd, setting=name, m=m, grp=g, model=model, prior=pr, traj=tj, take=tk if name == 'take06_05' else 'pd1', P2036=c['P'][IY[2036]], B2036=c['B'][IY[2036]], B2045=c['B'][IY[2045]], first75=first_year(c['B']), curveB=c['B'], curveP=c['P']))
D = pd.DataFrame(rows)
T = D.drop(columns=['curveB', 'curveP']); T['inc'] = T.B2036 - T.P2036
agg = lambda g: pd.Series(dict(n=len(g), P_med=g.P2036.median(), B_med=g.B2036.median(), B_min=g.B2036.min(), B_max=g.B2036.max(), inc_med=(g.B2036 - g.P2036).median(), B2045=g.B2045.median(), n_ge75=int((g.B2036 >= GOAL).sum()), ever75=int(g.first75.notna().sum()), first75_med=g.first75.median()))
S = T.groupby(['setting', 'm', 'take', 'traj']).apply(agg, include_groups=False).reset_index(); S.to_csv(O / 'mexico_table.csv', index=False)
Sm = T.groupby(['setting', 'm', 'take', 'traj', 'model']).apply(agg, include_groups=False).reset_index()
Sp = T[T.prior == 'noprior'].groupby(['setting', 'm', 'take', 'traj']).apply(agg, include_groups=False).reset_index()
lines = ['MEXICO CITY BOOSTER HEADROOM (2036 under-2 symptomatic VE, 2035 booster, 12 fits: agebinned/infnum x noprior/prior x 3 seeds); median [min-max]', '']
for _, r in S.iterrows(): lines.append(f"{r.setting:10s} m={r.m:<4} take={r['take']!s:5s} {r.traj:5s}: primary {100*r.P_med:4.0f}%  booster {100*r.B_med:4.0f}% [{100*r.B_min:.0f}-{100*r.B_max:.0f}]  incr {100*r.inc_med:4.0f}  2045 {100*r.B2045:4.0f}%  >=75% in 2036: {int(r.n_ge75)}/{int(r.n)}  ever: {int(r.ever75)}/{int(r.n)} (median first year {r.first75_med})")
lines += ['', 'BY STRUCTURE (take 0.6, m 0.43)']
for _, r in Sm[(Sm.setting == 'take06_05') & (Sm['take'] == 0.6) & (Sm.m == 0.43)].iterrows(): lines.append(f"  {r.model:10s} {r.traj:5s}: booster {100*r.B_med:.0f}% [{100*r.B_min:.0f}-{100*r.B_max:.0f}]")
lines += ['', 'NO-PRIOR FITS ONLY (primary set), take 0.6, m 0.43']
for _, r in Sp[(Sp.setting == 'take06_05') & (Sp['take'] == 0.6) & (Sp.m == 0.43)].iterrows(): lines.append(f"  {r.traj:5s}: booster {100*r.B_med:.0f}% [{100*r.B_min:.0f}-{100*r.B_max:.0f}], primary {100*r.P_med:.0f}%")
A = []
for m, f in ((0.43, 'anchor_ve_by_take_m0.43.jsonl'), (1.0, 'anchor_ve_by_take_m1.0.jsonl')):
    for l in open(O / f):
        r = json.loads(l); r['m'] = m; A.append(r)
A = pd.DataFrame(A); A = A[A.feasible]; Aa = A.groupby(['m', 'T']).agg(ve_det=('ve_det', 'median'), lo=('ve_det', 'min'), hi=('ve_det', 'max'), ve_sev=('ve_sev', 'median'), n=('ve_det', 'size')).reset_index()
lines += ['', 'ANCHOR: direct VE of any symptomatic RV over 4.4-12 months vs course take (trial: 70%, CI 46-84), median [min-max] over fits']
for _, r in Aa.iterrows(): lines.append(f"  m={r.m} take={r['T']:.1f}: ve_det {100*r.ve_det:.0f}% [{100*r.lo:.0f}-{100*r.hi:.0f}]  ve_sev {100*r.ve_sev:.0f}%  (n={int(r.n)})")
(O / 'mexico_summary.txt').write_text('\n'.join(lines)); print('\n'.join(lines))

col = dict(fast='C0', mid='C2', slow='C1', none='C3')
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for a, tk in zip(ax, (0.6, 0.5)):
    for tj in TR:
        g = D[(D.setting == 'take06_05') & (D.m == 0.43) & (D['take'] == tk) & (D.traj == tj)]
        Bc = np.array([c for c in g.curveB]); a.plot(YEARS, 100 * np.nanmedian(Bc, 0), color=col[tj], label=f'{tj} (booster)'); a.fill_between(YEARS, 100 * np.nanmin(Bc, 0), 100 * np.nanmax(Bc, 0), color=col[tj], alpha=.12)
        Pc = np.array([c for c in g.curveP]); a.plot(YEARS, 100 * np.nanmedian(Pc, 0), color=col[tj], ls=':', lw=1)
    a.axhline(75, color='k', ls='--', lw=.8); a.set_title(f'Mexico City, course take {tk} (m = 0.43)'); a.set_xlabel('year'); a.axvline(2035, color='gray', lw=.6)
ax[0].set_ylabel('under-2 symptomatic VE (%)'); ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(H / 'figures/mexico_headroom.png', dpi=110)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for m, ls in ((0.43, '-'), (1.0, '--')):
    a_ = Aa[Aa.m == m]; ax[0].plot(a_['T'], 100 * a_.ve_det, ls, marker='o', label=f'm = {m}'); ax[0].fill_between(a_['T'], 100 * a_.lo, 100 * a_.hi, alpha=.12)
ax[0].axhspan(46, 84, color='gray', alpha=.15); ax[0].axhline(70, color='k', lw=.8); ax[0].set_xlabel('course take'); ax[0].set_ylabel('direct VE, any RV gastroenteritis, 4.4-12 mo (%)'); ax[0].set_title('Anchor: Salinas 2005 (70%, CI 46-84)'); ax[0].legend()
w = .2
for i, (m, mm) in enumerate(((0.43, 0.43), (1.0, 1.0))):
    for j, tj in enumerate(TR):
        r = S[(S.setting == 'pd1_bt1') & (S.m == mm) & (S.traj == tj)].iloc[0]; ax[1].bar(j + (i - .5) * w * 1.8, 100 * r.B_med, w * 1.7, color=col[tj], alpha=1 if i == 0 else .5, yerr=[[100 * (r.B_med - r.B_min)], [100 * (r.B_max - r.B_med)]], capsize=2)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(TR); ax[1].axhline(75, color='k', ls='--', lw=.8); ax[1].set_title('Take ceiling, per-dose take 1: m = 0.43 (dark), m = 1 (light)', fontsize=10); ax[1].set_ylabel('2036 VE (%)'); ax[1].set_ylim(0, 105)
fig.tight_layout(); fig.savefig(H / 'figures/mexico_anchor_ceiling.png', dpi=110)
