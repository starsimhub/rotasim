"""Exp 178 analysis: anchored Mexico refits (8 fits) against the exp159 unanchored fits. Writes outputs/anchored_fit_table.csv, outputs/anchored_fit_summary.txt, figures/anchored_fits.png. Anchor VE = cohort-ODE direct VE of detected symptomatic RV, 4.4-12 months, take 0.6, m = 1, doses 60 and 120 d (target 0.70, SD 0.097)."""
import json, pathlib, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent; O = H / 'outputs'; (H / 'figures').mkdir(exist_ok=True); rows = []
for m in ('agebinned', 'infnum'):
    for p in ('noprior', 'prior'):
        base = [json.loads(l) for l in open(H.parent / f'159_mexico_wide_bounds/outputs/fits_mexico_{m}_{p}.jsonl')][0]
        b0 = base['loglik'] + base.get('log_prior', 0.0)
        for r in map(json.loads, open(O / f'fits_mexico_{m}_{p}.jsonl')):
            bp = r['best_params']; sus1 = bp['sus_after_1']
            rows.append(dict(model=m, prior=p, seed=r['seed'], anchor_ve=r['anchor_ve'], anchor_ll=r['anchor_ll'], cohort_ll=r['loglik'], log_prior=r['log_prior'], cost_vs_exp159=b0 - (r['loglik'] + r['log_prior']), sus_after_1=sus1, sus_r2=bp['sus_r2'], sus_r3=bp['sus_r3'], mat_d=r['mat_mean_d'], sym=[round(x, 3) for x in r['sym']]))
D = pd.DataFrame(rows); D.to_csv(O / 'anchored_fit_table.csv', index=False); (O / 'anchored_fit_summary.txt').write_text(D.round(3).to_string(index=False)); print(D.round(3).to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(10, 4)); lab = [f'{r.model}\n{r.prior}\n{r.seed}' for r in D.itertuples()]
ax[0].bar(range(len(D)), 100 * D.anchor_ve, color=['C0' if m == 'agebinned' else 'C1' for m in D.model]); ax[0].axhspan(46, 84, color='gray', alpha=.2); ax[0].axhline(70, color='k', lw=.8); ax[0].set_xticks(range(len(D))); ax[0].set_xticklabels(lab, fontsize=6); ax[0].set_ylabel('anchor VE (%), take 0.6, m = 1'); ax[0].set_title('Anchored fits: Salinas 70% (46-84)')
ax[1].bar(range(len(D)), D.cost_vs_exp159, color=['C0' if m == 'agebinned' else 'C1' for m in D.model]); ax[1].set_xticks(range(len(D))); ax[1].set_xticklabels(lab, fontsize=6); ax[1].set_ylabel('cohort log-lik cost vs exp159 (incl. prior)'); ax[1].set_title('Cost of the anchor')
fig.tight_layout(); fig.savefig(H / 'figures/anchored_fits.png', dpi=110)
