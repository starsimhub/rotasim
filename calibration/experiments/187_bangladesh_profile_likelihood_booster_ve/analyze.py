"""Exp 187 analysis. Stage 0 (take profile) and the profiles at take 0.6 (and 0.9 if run): log-likelihood, PROVIDE anchor VE and 2036 under-2 booster VE (2035 booster, booster take 0.85) by decline. Writes outputs/analysis_summary.txt, outputs/profile_table_take*.csv, figures/profiles.png."""
import json, pathlib, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent; O = H / 'outputs'


def ve_table(fits_name, grp_fn):
    f = O / fits_name; raw = O / ('raw_' + fits_name)
    if not f.exists(): return None
    F = [r for r in (json.loads(l) for l in open(f)) if r['logp'] < 0]; Y = {}
    if raw.exists():
        for l in open(raw):
            r = json.loads(l)
            if r.get('kind') == 'year' and r.get('year') == 2036: Y.setdefault((r['grp'], r['traj']), {})[r['scen']] = r['inc_lt2']
    rows = []
    for r in F:
        row = dict(param=r['param'], grid_index=r['grid_index'], value=round(r['value'], 3), take=r['take'], logp=round(r['logp'], 2), nh_logL=round(r['nh_logL'], 2), anchor_y1=round(r['ve_y1'], 3), anchor_y2=round(r['ve_y2'], 3))
        for tj in ('fast', 'slow', 'none'):
            d = Y.get((grp_fn(r), tj), {}); row['ve_' + tj] = round(1 - d['B2035'] / d['U'], 3) if 'B2035' in d and 'U' in d else np.nan; row['prim_' + tj] = round(1 - d['P'] / d['U'], 3) if 'P' in d and 'U' in d else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


out = []
S0 = ve_table('profile_fits_stage0.jsonl', lambda r: f"b_take_{r['grid_index']}_t{r['take']}")
if S0 is not None:
    S0 = S0.sort_values('take'); best = S0.logp.max(); S0['cost_vs_best'] = (S0.logp - best).round(2); S0.to_csv(O / 'stage0_take_table.csv', index=False)
    out += ['STAGE 0: take profile (refit of all 12 other parameters at each fixed take; best-take log-lik %.2f)' % best, S0.to_string(index=False), '']
tabs = {}
for t in ('0.6', '0.9'):
    T = ve_table(f'profile_fits_take{t}.jsonl', lambda r: f"b_{r['param']}_{r['grid_index']}_t{r['take']}")
    if T is None: continue
    ref = S0.logp.max() if S0 is not None else T.logp.max(); T['d_vs_take_free_best'] = (T.logp - ref).round(2); T['d_vs_this_best'] = (T.logp - T.logp.max()).round(2); T.to_csv(O / f'profile_table_take{t}.csv', index=False); tabs[t] = T
    out += [f'PROFILES at take {t}: n={len(T)}', T.sort_values(['param', 'value']).to_string(index=False), '']
    for p, d in T.groupby('param'):
        ok = d[d.d_vs_this_best >= -2]; out.append(f"  {p}: points within 2 of this set's best {len(ok)}/{len(d)}; VE none {d.ve_none.min():.2f}-{d.ve_none.max():.2f} (median {d.ve_none.median():.2f}), fast {d.ve_fast.min():.2f}-{d.ve_fast.max():.2f}, slow {d.ve_slow.min():.2f}-{d.ve_slow.max():.2f}; anchor y1 {d.anchor_y1.min():.2f}-{d.anchor_y1.max():.2f}, y2 {d.anchor_y2.min():.2f}-{d.anchor_y2.max():.2f}")
    out.append('  all points: share with VE >= 75%%: none %.0f%%, slow %.0f%%, fast %.0f%%' % tuple(100 * (T['ve_' + k] >= .75).mean() for k in ('none', 'slow', 'fast'))); out.append('')
(O / 'analysis_summary.txt').write_text('\n'.join(out)); print('\n'.join(out))
if '0.6' in tabs:
    T = tabs['0.6']; fig, ax = plt.subplots(2, 4, figsize=(15, 6.5), sharey='row')
    for j, (p, d) in enumerate(T.groupby('param', sort=False)):
        d = d.sort_values('value'); ax[0, j].plot(d.value, d.d_vs_this_best, 'o-'); ax[0, j].axhline(-2, color='r', ls='--', lw=.8); ax[0, j].set_title(p); ax[0, j].set_ylim(min(-8, d.d_vs_this_best.min() - .5), .5)
        for tj, c in (('fast', 'C0'), ('slow', 'C1'), ('none', 'C3')): ax[1, j].plot(d.value, 100 * d['ve_' + tj], 'o-', color=c, label=tj)
        ax[1, j].axhline(75, color='k', ls=':', lw=.8); ax[1, j].set_xlabel(p)
    ax[0, 0].set_ylabel('profile log-lik relative to best'); ax[1, 0].set_ylabel('2036 under-2 VE (%)'); ax[1, 0].legend(title='decline'); fig.tight_layout(); fig.savefig(H / 'figures/profiles.png', dpi=110)
