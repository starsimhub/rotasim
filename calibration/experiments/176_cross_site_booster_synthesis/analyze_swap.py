"""Exp 176 part C: natural-immunity swap (sus_after_1, sus_r2, sus_r3) among the six Hasso infnum fits, base_beta re-matched to the recipient's own unvaccinated 2022 incidence. Writes outputs/swap_table.csv, outputs/swap_summary.txt, figures/swap_effect.png."""
import json, pathlib, collections
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; YEARS = list(range(2022, 2051)); IY = {y: i for i, y in enumerate(YEARS)}
inc0 = {}; inc = collections.defaultdict(lambda: collections.defaultdict(dict)); match = []
for l in open(HERE / 'outputs/raw_swap_sus.jsonl'):
    r = json.loads(l)
    if r.get('infeasible'): continue
    if r['kind'] == 'match': match.append(r); continue
    k = (tuple(r['recv']), tuple(r['donor']) if r['donor'] else None, r['traj'])
    if r['kind'] == 'burnin': inc0[k] = r['inc0']
    elif r['kind'] == 'year': inc[k][r['scen']][r['year']] = r['inc_lt2']
VE = {}
for k, d in inc.items():
    U = np.array([d['U'][y] for y in YEARS]); B = np.array([d['B2035'].get(y, np.nan) for y in YEARS]); VE[k] = np.where(U >= .05 * inc0[k], 1 - B / np.maximum(U, 1e-12), np.nan)
v36 = lambda k: VE[k][IY[2036]]
L = ['Natural-immunity swap, Hasso infnum fits, course take 0.6, booster 2035, 2036 VE: own fit -> fit with the donor fit sus_after_1, sus_r2, sus_r3 (base_beta re-matched to own incidence)', '']; CSV = ['recipient,donor,decline,own_2036,swapped_2036,delta,within_site,beta_own,beta_matched,match_err']
mt = {(tuple(m['recv']), tuple(m['donor']), m['traj']): m for m in match}; D = collections.defaultdict(list)
for (rv, dn, tr), v in sorted(VE.items(), key=lambda kv: str(kv[0])):
    if dn is None: continue
    own = v36((rv, None, tr)); sw = v36((rv, dn, tr)); ws = rv[0] == dn[0]; D[(rv[0], tr, ws)].append(sw - own); m = mt[(rv, dn, tr)]
    CSV.append(f'{rv[0]} {rv[2]},{dn[0]} {dn[2]},{tr},{own:.4f},{sw:.4f},{sw - own:.4f},{int(ws)},{m["beta_own"]:.3f},{m["beta"]:.3f},{m["match_err"]:.2e}'); L.append(f'  {rv[0]:10s} {rv[2]} <- {dn[0]:10s} {dn[2]} {tr:4s}: {100 * own:.0f}% -> {100 * sw:.0f}% ({100 * (sw - own):+.0f}){" (same site)" if ws else ""}; beta {m["beta_own"]:.2f} -> {m["beta"]:.2f}, match err {m["match_err"]:.1e}')
L += ['', 'Mean change in 2036 VE (points) by recipient site, decline and donor type']
for (s, tr, ws), a in sorted(D.items()): L.append(f'  {s:10s} {tr:4s} donor {"same site" if ws else "other site"}: mean {100 * np.mean(a):+.1f}, range {100 * np.min(a):+.0f} to {100 * np.max(a):+.0f} (n={len(a)})')
L += ['', 'Own-fit 2036 VE by fit']
for k in sorted((k for k in VE if k[1] is None), key=str): L.append(f'  {k[0][0]:10s} {k[0][2]} {k[2]:4s}: {100 * v36(k):.0f}%')
(HERE / 'outputs/swap_summary.txt').write_text('\n'.join(L)); (HERE / 'outputs/swap_table.csv').write_text('\n'.join(CSV) + '\n'); print('\n'.join(L))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True); col = dict(india='#4C78A8', malawi='#54A24B', bangladesh='#F58518')
for a, tr in zip(ax, ('fast', 'none')):
    for i, s in enumerate(('india', 'malawi', 'bangladesh')):
        for ws, off, mk in ((True, -.12, 's'), (False, .12, 'o')):
            y = [100 * x for x in D[(s, tr, ws)]]; a.plot(np.full(len(y), i + off) + np.random.default_rng(1).uniform(-.04, .04, len(y)), y, mk, color=col[s], mfc=col[s] if not ws else 'white', ms=7)
    a.axhline(0, color='#999', lw=1); a.set_xticks(range(3)); a.set_xticklabels(['India', 'Malawi', 'Bangladesh']); a.set_title({'fast': 'Fast decline', 'none': 'No decline'}[tr], loc='left'); a.set_xlabel('Recipient site')
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
ax[0].set_ylabel('Change in 2036 booster VE (points)'); ax[0].plot([], [], 's', mfc='white', mec='k', label='donor: other seed, same site'); ax[0].plot([], [], 'o', color='k', label='donor: other site'); ax[0].legend(frameon=False, fontsize=9, loc='lower left')
fig.suptitle('Swapping natural immunity (sus_after_1, sus_r2, sus_r3) between Hasso infnum fits, base_beta re-matched', x=0.01, ha='left'); fig.tight_layout(); fig.savefig(HERE / 'figures/swap_effect.png', dpi=150)
