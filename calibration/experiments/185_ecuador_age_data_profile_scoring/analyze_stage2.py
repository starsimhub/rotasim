"""Exp 185 stage 2 analysis: the Ecuador-augmented profile refits (profile_fits_ecu.jsonl) and their forecasts (raw_profile_ecu.jsonl). Writes outputs/stage2_table.csv, outputs/stage2_summary.txt, figures/stage2_profiles.png. Compares with the exp184 profiles (no Ecuador terms)."""
import json, pathlib, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent; O = H / 'outputs'
F = [json.loads(l) for l in open(O / 'profile_fits_ecu.jsonl')]; Y = {}
if (O / 'raw_profile_ecu.jsonl').exists():
    for l in open(O / 'raw_profile_ecu.jsonl'):
        r = json.loads(l)
        if r['kind'] == 'year' and r['year'] == 2036: Y.setdefault((r['grp'], r['traj']), {})[r['scen']] = r['inc_lt2']
rows = []
for r in F:
    x = dict(zip(r['names'], r['x'])); row = dict(param=r['param'], grid_index=r['grid_index'], value=round(r['value'], 3), cohort_logp=round(r['logp'], 2), ll_ecu=round(r['ll_ecu'], 2), total=round(r['total'], 2), beta_rescale_log=round(r['c'], 2), p_symp_order3plus=round(x['p_symp_order3plus'], 3))
    for tj in ('fast', 'slow', 'none'):
        d = Y.get((f"ecu_{r['param']}_{r['grid_index']}", tj), {}); row['ve_' + tj] = round(1 - d['B2035'] / d['U'], 3) if 'B2035' in d and 'U' in d else np.nan
    rows.append(row)
T = pd.DataFrame(rows); T['d_vs_best'] = (T.total - T.total.max()).round(2); T.to_csv(O / 'stage2_table.csv', index=False)
out = [f'STAGE 2: {len(T)} refits (best total {T.total.max():.2f}; stage 1 best -277.86)', T.sort_values(['param', 'value']).to_string(index=False), '']
for thr in (2, 4):
    k = T[T.d_vs_best >= -thr]; out.append(f'within {thr} of best total: n={len(k)}; VE none {k.ve_none.min():.2f}-{k.ve_none.max():.2f} (median {k.ve_none.median():.2f}), slow {k.ve_slow.min():.2f}-{k.ve_slow.max():.2f}, fast {k.ve_fast.min():.2f}-{k.ve_fast.max():.2f}; >=75% under none: {(k.ve_none >= .75).sum()}/{len(k)}; under slow: {(k.ve_slow >= .75).sum()}/{len(k)}')
out.append('all refits: VE none %.2f-%.2f (median %.2f)' % (T.ve_none.min(), T.ve_none.max(), T.ve_none.median()))
(O / 'stage2_summary.txt').write_text('\n'.join(out)); print('\n'.join(out))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for p, d in T.groupby('param'): ax[0].scatter(d.d_vs_best.clip(lower=-30), 100 * d.ve_none, label=p, s=40)
ax[0].axvline(-4, color='gray', ls='--', lw=.8); ax[0].axhline(75, color='k', ls=':', lw=.8); ax[0].set_xlabel('combined log-lik relative to best (cohort + Ecuador; clipped at -30)'); ax[0].set_ylabel('2036 under-2 VE, no decline (%)'); ax[0].legend(fontsize=7)
for p, d in T.groupby('param'): ax[1].scatter(d.p_symp_order3plus, 100 * d.ve_none, s=40, label=p)
ax[1].set_xlabel('p_symp_order3plus'); ax[1].set_ylabel('VE none (%)'); fig.tight_layout(); fig.savefig(H / 'figures/stage2_profiles.png', dpi=110)
