# Exp 180 — MCMC on the India (Vellore/TN) cohort likelihood: the posterior is broad and curved, and the chains did not converge in 8000 steps

**Date:** README 2026-12-14; flat-prior chains 3000 steps run 2026-12-14/15 and extended to 8000 steps (finished 2026-12-16, zebra); written 2026-12-17.

**Question.** Every fit in the booster arc was a point estimate. How well does the exp148 composite cohort likelihood (Poisson symptomatic incidence by age, repeat-infection fraction, first-infection times, Tamil Nadu VE anchor 0.355 +/- 0.036, N(0.5, 0.25) prior on course take) pin the 12 natural-history parameters plus course take, and how much of India's booster VE spread comes from that uncertainty ([exp181](../181_india_posterior_booster_forecast/SUMMARY.md))? Design and predictions are in `README.md`.

**Result.** **The likelihood constrains only a few things: course take (90% interval 0.48-0.90, median 0.69), P(symptomatic) at order 1 (0.22-0.57, median 0.38) and the transmission level. `sus_after_1`, `sus_r2`, `sus_r3`, `p_symp_order2`, `p_symp_order3plus` and the maternal/titer parameters have 90% intervals covering 77-91% of their bounds (`sus_after_1` 0.26-0.97, `sus_r2` 0.04-0.91, `sus_r3` 0.03-0.88). The sampler did not converge: after 8000 steps (burn-in 4000, 4 ensembles x 28 walkers, acceptance about 0.15) split R-hat is 1.24 to 4.07 for all 13 parameters and the effective sample size is only 32 to 74 per parameter, so the intervals are indicative, not converged posterior quantiles.**

![Marginal posteriors of the 13 parameters, flat priors, by ensemble, with R-hat and median log-posterior trace](figures/posterior_flat.png)

Flat priors, 8000 steps, burn 4000 (`outputs/posterior_summary_flat.csv`):

| Parameter | Median | 90% interval | 90% width / bound range | R-hat |
|---|---|---|---|---|
| `sus_after_1` | 0.63 | 0.26-0.97 | 0.79 | 2.52 |
| `sus_r2` | 0.39 | 0.04-0.91 | 0.88 | 1.24 |
| `sus_r3` | 0.28 | 0.03-0.88 | 0.85 | 4.07 |
| `p_symp_order1` | 0.38 | 0.22-0.57 | 0.35 | 1.84 |
| `p_symp_order2` | 0.41 | 0.10-0.86 | 0.77 | 1.81 |
| `p_symp_order3plus` | 0.34 | 0.03-0.91 | 0.87 | 1.69 |
| course take | 0.69 | 0.48-0.90 | 0.54 | 1.72 |
| `maternal_efficacy` | 0.57 | 0.51-0.79 | 0.58 | 2.15 |
| `log_base_beta` | -1.59 | -2.66 to -0.91 | 0.37 | 2.75 |

The four ensembles settle at the same log-posterior (median over the last half -279.0, -278.5, -278.4, -278.7; best sample -274.4) but their parameter medians differ (`sus_r3` 0.15, 0.35, 0.28, 0.38; `sus_after_1` 0.53, 0.71, 0.64, 0.62), consistent with a flat, curved ridge that the stretch move crosses slowly rather than several separate modes.

![Posterior correlation matrix, flat priors](figures/corr_flat.png)

![Marginal posteriors with the exp148 literature priors added (3000 steps only)](figures/posterior_litprior.png)

## Observations

1. **Not converged.** All 13 R-hat values exceed 1.2 (smallest `sus_r2` 1.24, largest `sus_r3` 4.07), after growing from 3000 to 8000 steps. Integrated autocorrelation times are 215-500 steps, so 4000 post-burn steps per ensemble give 32-74 effective ensemble-mean draws per parameter. The earlier 3000-step analysis (R-hat 2.1-4.3) is in `outputs/analysis_burn0.5.txt`; that file is the 3000-step output and is superseded by `outputs/posterior_summary_flat.csv` for the flat prior.
2. **Course take is informed by the VE anchor, but not tightly.** Median 0.69, 90% interval 0.48-0.90 (prior N(0.5, 0.25) inside the likelihood). [Exp183](../183_india_cohort_mcmc_take_fixed/SUMMARY.md) later fixes take for that reason.
3. **A transmission-susceptibility ridge.** Posterior correlation of `log_base_beta` with `sus_r2` and `sus_r3` is -0.58 for both and with `sus_after_1` -0.34. `sus_after_1` and `p_symp_order2` are anti-correlated (-0.52), and `p_symp_order2` and course take are correlated (+0.42).
4. **Maternal-antibody and titer parameters are prior-limited or pile at a bound.** `titer_gsd` (width 0.91 of range) and `hill_slope` (0.88) are flat; `maternal_efficacy` (median 0.57), `log_titer_median` and `titer_half_life_days` (median 29 d) pile at their lower bounds (0.5, log 4, 25 d).
5. **Literature priors narrow the P(symptomatic) parameters, not the susceptibility ones (3000 steps only, R-hat 1.2-5.3).** With the exp148 Gaussian priors `p_symp_order2` becomes 0.15-0.43 (median 0.29) and `p_symp_order3plus` 0.04-0.34 (median 0.19); `sus_after_1` median stays 0.64 and `sus_r2` moves to 0.70 (from 0.39 flat). The literature values are from the same Vellore cohort the likelihood uses, so the flat prior is the main analysis; the litprior chain was not extended.
6. **Prediction check (README, stated before running).**
   - (1) Course take 90% interval within 0.55-0.85: wrong (0.48-0.90).
   - (2) `sus_after_1` and `sus_r2` 90% width under 0.4: wrong (0.79, 0.88). `sus_r3` and `p_symp_order3plus` width over 0.5: right (0.85, 0.87). Maternal-antibody parameters mostly prior-limited: right for `titer_gsd` and `hill_slope`; `titer_half_life_days` and `log_titer_median` are 0.38 and 0.34 of the range, piled at the lower bound.
   - (3) `base_beta` correlated with `sus_*` above 0.5 in absolute value: right for `sus_r2` and `sus_r3` (-0.58), not for `sus_after_1` (-0.34).
   - (4) Flat `sus_after_1` median at or above the exp148 litprior fits (0.64-0.73) or equal: roughly equal (0.63; litprior chain 0.64).
   - (5) R-hat under 1.1 for natural-history parameters: wrong, none below 1.24. The README's own "wrong if" condition (R-hat over 1.5 for the main parameters) is met for `sus_after_1` (2.52) and `sus_r3` (4.07), although the ensembles agree on log-posterior and show no separate mode.

## Acceptance

Usable for one claim only: the cohort data leave `sus_after_1`, `sus_r2`, `sus_r3` and `p_symp_order2`/`order3plus` spread over most of their ranges, so one point fit is not a stable basis for booster VE (see [exp181](../181_india_posterior_booster_forecast/SUMMARY.md)). Not usable as a converged posterior: R-hat over 1.2, 32-74 effective draws, composite likelihood (the same child contributes to several terms, so intervals are probably too narrow), no model-structure uncertainty. The litprior run is 3000 steps. Exp181's draws come from the earlier 3000-step flat samples (`../181_india_posterior_booster_forecast/outputs/draws_flat.json`); `outputs/posterior_samples_flat.npy` now holds the 8000-step samples (22,400 thinned draws) and would give different draws.

## Next

- [Exp181](../181_india_posterior_booster_forecast/SUMMARY.md): booster VE propagated through 60 of these draws (provisional).
- [Done] Exp183 (course take fixed at 0.6, still R-hat over 1.1) and [exp184](../184_india_profile_likelihood_booster_ve/SUMMARY.md) (profile likelihoods) as alternatives to MCMC for bounding the VE sensitivity.
- Optional: nested sampling or a faster solver (`max_step` 60 d, about 3x) if a converged posterior is needed.

## Artifacts

`README.md` (design, predictions), `mcmc.py` (stretch-move sampler), `analyze.py` (R-hat, autocorrelation, summaries; run locally with burn 0.5), `after_mcmc.sh`; `outputs/posterior_summary_{flat,litprior}.csv`, `outputs/posterior_corr_flat.csv`, `outputs/posterior_samples_{flat,litprior}.npy` (thinned pooled draws; flat is 8000 steps), `outputs/analysis_burn0.5.txt` (3000-step analysis), `outputs/chain_*.npz` (not committed, 36-100 MB); `figures/posterior_flat.png`, `figures/corr_flat.png`, `figures/posterior_litprior.png`.
