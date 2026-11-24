"""Exp 160 summary: cost of fixing the Mexico City natural history at the literature values (constrained refit vs exp159 no-prior best), README decision rule, likelihood-component split.
Writes outputs/analysis.txt and figures/cost_of_fixing.png."""
import json, pathlib
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; (HERE / 'figures').mkdir(exist_ok=True)
REF = {m: max((json.loads(l) for l in open(HERE.parent / f'159_mexico_wide_bounds/outputs/fits_mexico_{m}_noprior.jsonl')), key=lambda r: r['objective']) for m in ('infnum', 'agebinned')}
THR = {'sigmat': (4, 4.74), 'all': (7, 7.03), 'velaz': (3, 3.91)}
NAMES = ['log_base_beta', 'sus_after_1', 'sus_r2', 'sus_r3', 'log_titer_median', 'titer_gsd', 'titer_half_life_days', 'hill_slope', 'maternal_efficacy']
out = ['model variant | seeds | loglik (range) | cost vs exp159 | df, threshold | verdict | first / repeat / diarrhea cost | sym | base_beta (exp159) | FOI/day (exp159)']; rows = {}
for m, v in (('infnum', 'sigmat'), ('agebinned', 'sigmat'), ('infnum', 'all'), ('infnum', 'velaz'), ('agebinned', 'velaz')):
    R = [json.loads(l) for l in open(HERE / f'outputs/fits_fixed_{m}_{v}.jsonl')]; b = max(R, key=lambda r: r['loglik']); ref = REF[m]; cost = ref['loglik'] - b['loglik']; df, th = THR[v]; rows[(m, v)] = (b, cost)
    comp = [ref[k] - b[k] for k in ('ll_first', 'll_repeat', 'll_diarrhea')]
    out.append(f"{m} {v} | {len(R)} | {b['loglik']:.2f} ({min(r['loglik'] for r in R):.2f} to {max(r['loglik'] for r in R):.2f}) | {cost:.2f} | {df}, {th} | {'REJECTED' if cost > th + 1 else 'borderline' if cost > th - 1 else 'not rejected'} | "
               f"{comp[0]:.2f} / {comp[1]:.2f} / {comp[2]:.2f} | {np.round(b['sym'], 2).tolist()} | {b['base_beta']:.4f} ({ref['base_beta']:.4f}) | {b['foi_per_day']:.4f} ({ref['foi_per_day']:.4f})")
out.append(''); out.append('best-fit nuisance parameters (seed spread in maternal_efficacy/titer parameters = flat directions; loglik identical to 0.01):')
for (m, v), (b, c) in rows.items():
    bp = b['best_params']; out.append(f"{m} {v} (mat {b['mat_mean_d']:.0f} d): " + ', '.join(f'{n}={bp[n]:.3f}' for n in NAMES))
(HERE / 'outputs/analysis.txt').write_text('\n'.join(out) + '\n'); print('\n'.join(out))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2)); lab = ['infnum\nlit. sigma\n+ maternal', 'age_binned\nlit. sigma\n+ maternal', 'infnum\n+ P(symp)', 'infnum\nVelazquez\nsigma', 'age_binned\nVelazquez\nsigma']; keys = list(rows)
costs = [rows[k][1] for k in keys]; ths = [THR[k[1]][1] for k in keys]
ax[0].bar(range(len(keys)), costs, color='#c2410c'); ax[0].scatter(range(len(keys)), ths, color='k', marker='_', s=900, zorder=3, label='rejection threshold (chi-square 95%/2)')
ax[0].set_yscale('log'); ax[0].set_xticks(range(len(keys))); ax[0].set_xticklabels(lab, fontsize=8); ax[0].set_ylabel('log-likelihood cost vs exp159 best'); ax[0].legend(fontsize=7); ax[0].grid(alpha=.25, axis='y'); ax[0].set_title('Cost of fixing literature values', fontsize=10)
for i, c in enumerate(costs): ax[0].text(i, c * 1.1, f'{c:.1f}', ha='center', fontsize=9)
comps = np.array([[REF[k[0]][p] - rows[k][0][p] for p in ('ll_first', 'll_repeat', 'll_diarrhea')] for k in keys]); bot = np.zeros(len(keys))
for j, (n, c) in enumerate(zip(('first infection', 'repeat infection', 'diarrhea-by-age'), ('#1d4fd7', '#7a8b99', '#d9a400'))): ax[1].bar(range(len(keys)), comps[:, j], bottom=bot, color=c, label=n); bot += comps[:, j]
ax[1].set_xticks(range(len(keys))); ax[1].set_xticklabels(lab, fontsize=8); ax[1].set_title('Where the cost arises (log-likelihood component)', fontsize=10); ax[1].legend(fontsize=7); ax[1].grid(alpha=.25, axis='y')
fig.suptitle('Exp 160: Mexico City cohort with natural history held at the literature values', fontsize=10.5); fig.tight_layout(); fig.savefig(HERE / 'figures/cost_of_fixing.png', dpi=130)
