"""Exp 161: projected <2 y symptomatic VE (primary only; blind 9-month booster from 2035) for the exp161 Hasso fits vs the cohort / surveillance fits and earlier Hasso fits of exp140 (mode A, common course take 0.7 capped where infeasible).
Writes figures/booster_projection.png and outputs/booster_table.txt."""
import json, pathlib, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; X140 = HERE.parent / '140_booster_forecast_rollout_series/outputs/raw_results.jsonl'
YEARS = list(range(2022, 2051)); rd = lambda p: [json.loads(l) for l in open(p)]
RAW = [r for r in rd(X140) if r.get('mode') == 'B'] + rd(HERE / 'outputs/booster_raw.jsonl')
def fam(site, g):
    if g.startswith('hasso161_'): return {'free': 'exp161 free (infnum)', 'velaz': 'exp161 Velazquez sigma fixed', 'gladsig': 'exp161 Gladstone sigma fixed', 'vellore': 'exp161 Vellore values fixed'}[g.split('_')[1].split('|')[0]]
    if g.startswith('hasso'): return 'earlier Hasso fits (exp132/127/141)'
    if 'age_binned' in g and g.startswith('cohort'): return 'cohort age_binned'
    if g.startswith('infnum+age'): return 'Malawi surveillance infnum+age'
    return None
COL = {'cohort age_binned': ('#303A44', '-'), 'Malawi surveillance infnum+age': ('#303A44', '-'), 'earlier Hasso fits (exp132/127/141)': ('#7a8b99', '--'), 'exp161 free (infnum)': ('#1d4fd7', '-'), 'exp161 Velazquez sigma fixed': ('#1a9e8a', '-'), 'exp161 Gladstone sigma fixed': ('#7a3fa0', ':'), 'exp161 Vellore values fixed': ('#c2410c', '-')}
yr = {}; burn = {}
for r in RAW:
    k = (r['site'], r['grp'], r['seed'])
    if r.get('kind') == 'burnin': burn[k] = r['inc0']
    if r.get('kind') == 'year': yr.setdefault(k, {}).setdefault(r['scen'], {})[r['year']] = r
rows = {}
for k, d in yr.items():
    site, g, sd = k; f = fam(site, g)
    if f is None or 'U' not in d or 'B2035' not in d: continue
    inc0 = burn[k]; U = np.array([d['U'][y]['inc_lt2'] for y in YEARS]); P = np.array([d['P'][y]['inc_lt2'] for y in YEARS]); B = np.array([d['B2035'][y]['inc_lt2'] if y in d['B2035'] else np.nan for y in YEARS])
    ok = U >= 0.05 * inc0
    VP = np.where(ok, 1 - P / np.maximum(U, 1e-12), np.nan); VB = np.where(ok & np.isfinite(B), 1 - B / np.maximum(U, 1e-12), np.nan)
    rows.setdefault((site, f), []).append((VP, VB, VB - VP))
fig, ax = plt.subplots(2, 3, figsize=(14, 7.2), sharex=True); lines = ['site | group | n | VE primary-only 2034 / 2045 | VE with 2035 booster 2036 / 2045 | booster increment 2036 / 2045']
for j, site in enumerate(('malawi', 'bangladesh', 'india')):
    for f, (c, ls) in COL.items():
        R = rows.get((site, f))
        if not R: continue
        VB = np.nanmedian([r[1] for r in R], axis=0) * 100; D = np.nanmedian([r[2] for r in R], axis=0) * 100; VP = np.nanmedian([r[0] for r in R], axis=0) * 100
        ax[0, j].plot(YEARS, VB, ls, color=c, lw=2, label=f); ax[1, j].plot(YEARS, D, ls, color=c, lw=2); ax[0, j].plot(YEARS, VP, color=c, lw=.8, alpha=.5)
        i = lambda y: YEARS.index(y); lines.append(f"{site} | {f} | {len(R)} | {VP[i(2034)]:.1f} / {VP[i(2045)]:.1f} | {VB[i(2036)]:.1f} / {VB[i(2045)]:.1f} | {D[i(2036)]:.1f} / {D[i(2045)]:.1f}")
    ax[0, j].set_title(site.capitalize(), fontsize=12); ax[0, j].axvline(2035, color='k', lw=.6, ls=':'); ax[1, j].axvline(2035, color='k', lw=.6, ls=':'); ax[1, j].set_xlabel('year')
    for a in ax[:, j]: a.grid(alpha=.25)
ax[0, 0].set_ylabel('under-2 symptomatic VE (%)\n(thick: with 2035 booster; thin: primary only)'); ax[1, 0].set_ylabel('booster increment (points)'); ax[0, 0].legend(fontsize=7, loc='lower right')
fig.suptitle('Projected VE with a blind 9-month booster from 2035: fits with fixed natural history vs cohort-supported fits (exp140 mode B rules, take 0.7 or capped)', fontsize=10.5); fig.tight_layout(); fig.savefig(HERE / 'figures/booster_projection.png', dpi=140)
(HERE / 'outputs/booster_table.txt').write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))
