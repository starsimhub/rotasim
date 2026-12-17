"""Exp 184 analysis: profile log-posterior and booster VE (2036, under-2, 2035 booster, take 0.6) along each profile. Writes outputs/profile_table.csv, outputs/profile_summary.txt, figures/profiles.png."""
import json, pathlib, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent
F = [json.loads(l) for l in open(H / 'outputs/profile_fits.jsonl')]; Y = [r for r in (json.loads(l) for l in open(H / 'outputs/raw_profile.jsonl')) if r['kind'] == 'year' and r['year'] == 2036]
best = max(f['logp'] for f in F); MAP = json.load(open(H / 'outputs/map_start.json'))['logp']
rows = []
for k, f in enumerate(F):
    g = f"prof_{f['param']}_{f['grid_index']}"; row = dict(param=f['param'], value=round(f['value'], 3), dlogp=round(f['logp'] - best, 2), anchor_ve=round(f['ve_y1'], 3))
    for tj in ('fast', 'slow', 'none'):
        U = [r['inc_lt2'] for r in Y if r['grp'] == g and r['traj'] == tj and r['scen'] == 'U']; B = [r['inc_lt2'] for r in Y if r['grp'] == g and r['traj'] == tj and r['scen'] == 'B2035']
        row['ve_' + tj] = round(1 - B[0] / U[0], 3) if U and B else np.nan
    rows.append(row)
T = pd.DataFrame(rows); T.to_csv(H / 'outputs/profile_table.csv', index=False)
out = [f'best profile logp {best:.2f} (exp180 best chain sample {MAP:.2f}, take free)', T.to_string(index=False), '']
for p, d in T.groupby('param'):
    ok = d[d.dlogp >= -2]; out.append(f"{p}: grid points within 2 of best {len(ok)}/7 ({ok.value.min()} to {ok.value.max()}); VE none range over those {ok.ve_none.min():.2f}-{ok.ve_none.max():.2f} ({100 * (ok.ve_none.max() - ok.ve_none.min()):.0f} pts), fast {ok.ve_fast.min():.2f}-{ok.ve_fast.max():.2f}, slow {ok.ve_slow.min():.2f}-{ok.ve_slow.max():.2f}; all 7 points VE none range {d.ve_none.min():.2f}-{d.ve_none.max():.2f}; anchor VE {d.anchor_ve.min():.3f}-{d.anchor_ve.max():.3f}")
(H / 'outputs/profile_summary.txt').write_text('\n'.join(out)); print('\n'.join(out))
fig, ax = plt.subplots(2, 4, figsize=(15, 6.5), sharey='row')
for j, (p, d) in enumerate(T.groupby('param', sort=False)):
    ax[0, j].plot(d.value, d.dlogp, 'o-'); ax[0, j].axhline(-2, color='r', ls='--', lw=.8); ax[0, j].set_title(p); ax[0, j].set_ylim(min(-8, T.dlogp.min() - .5), 0.5)
    for tj, c in (('fast', 'C0'), ('slow', 'C1'), ('none', 'C3')): ax[1, j].plot(d.value, 100 * d['ve_' + tj], 'o-', color=c, label=tj)
    ax[1, j].axhline(75, color='k', ls=':', lw=.8); ax[1, j].set_xlabel(p)
ax[0, 0].set_ylabel('profile log-posterior\nrelative to best'); ax[1, 0].set_ylabel('2036 under-2 VE (%),\n2035 booster, take 0.6'); ax[1, 0].legend(title='decline')
fig.tight_layout(); fig.savefig(H / 'figures/profiles.png', dpi=110)
