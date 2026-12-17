"""Exp 188 analysis (Malawi). Profiles: joint log-likelihood, ITS and Madhi anchor VE and 2036 under-2 booster VE (2035 booster, booster take 0.85) by decline. Writes outputs/analysis_summary.txt, outputs/profile_table_take*.csv, figures/profiles.png."""
import json, pathlib, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent; O = H / 'outputs'


def ve_table(fits_name, grp_fn):
    f = O / fits_name; raw = O / 'raw_profile.jsonl'
    if not f.exists(): return None
    F = [json.loads(l) for l in open(f)]; Y = {}
    if raw.exists():
        for l in open(raw):
            r = json.loads(l)
            if r['kind'] == 'year' and r['year'] == 2036: Y.setdefault((r['grp'], r['traj']), {})[r['scen']] = r['inc_lt2']
    rows = []
    for r in F:
        row = dict(param=r['param'], grid_index=r['grid_index'], value=round(r['value'], 3), logp=round(r['logp'], 2), nh_logL=round(r['nh_logL'], 2), ve_its=round(r['ve_its'], 3), ve_madhi=round(r['ve_madhi'], 3), mat_d=round(r['mat_mean_d']))
        for tj in ('fast', 'slow', 'none'):
            d = Y.get((grp_fn(r), tj), {}); row['ve_' + tj] = round(1 - d['B2035'] / d['U'], 3) if 'B2035' in d and 'U' in d else np.nan; row['prim_' + tj] = round(1 - d['P'] / d['U'], 3) if 'P' in d and 'U' in d else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


out = []
T = ve_table('profile_fits.jsonl', lambda r: f"mw_{r['param']}_{r['grid_index']}")
if T is not None:
    T['d_vs_best'] = (T.logp - T.logp.max()).round(2); T.to_csv(O / 'profile_table.csv', index=False); out += [f'MALAWI PROFILES: n={len(T)} (best joint log-lik {T.logp.max():.2f}; exp174 wide fit -1454.40)', T.sort_values(['param', 'value']).to_string(index=False), '']
    for p, d in T.groupby('param'):
        ok = d[d.d_vs_best >= -2]; out.append(f"  {p}: points within 2 of best {len(ok)}/{len(d)}; VE none {d.ve_none.min():.2f}-{d.ve_none.max():.2f} (median {d.ve_none.median():.2f}), fast {d.ve_fast.min():.2f}-{d.ve_fast.max():.2f}, slow {d.ve_slow.min():.2f}-{d.ve_slow.max():.2f}; ITS under-1 VE {d.ve_its.min():.3f}-{d.ve_its.max():.3f}; Madhi {d.ve_madhi.min():.3f}-{d.ve_madhi.max():.3f}")
    out.append('  all points: share with VE >= 75%%: none %.0f%%, slow %.0f%%, fast %.0f%%; ITS inside 0.25-0.47: %d of %d' % (tuple(100 * (T['ve_' + k] >= .75).mean() for k in ('none', 'slow', 'fast')) + (int(((T.ve_its >= .25) & (T.ve_its <= .47)).sum()), len(T))))
(O / 'analysis_summary.txt').write_text('\n'.join(out)); print('\n'.join(out))
if T is not None:
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5), sharey='row')
    for j, (p, d) in enumerate(T.groupby('param', sort=False)):
        d = d.sort_values('value'); ax[0, j].plot(d.value, d.d_vs_best, 'o-'); ax[0, j].axhline(-2, color='r', ls='--', lw=.8); ax[0, j].set_title(p); ax[0, j].set_ylim(min(-8, d.d_vs_best.min() - .5), .5)
        for tj, c in (('fast', 'C0'), ('slow', 'C1'), ('none', 'C3')): ax[1, j].plot(d.value, 100 * d['ve_' + tj], 'o-', color=c, label=tj)
        ax[1, j].axhline(75, color='k', ls=':', lw=.8); ax[1, j].set_xlabel(p)
    ax[0, 0].set_ylabel('profile log-lik relative to best'); ax[1, 0].set_ylabel('2036 under-2 VE (%)'); ax[1, 0].legend(title='decline'); fig.tight_layout(); fig.savefig(H / 'figures/profiles.png', dpi=110)
