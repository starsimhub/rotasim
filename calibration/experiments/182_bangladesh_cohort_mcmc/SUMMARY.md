# Exp 182 — Bangladesh (MAL-ED) cohort MCMC did not converge: the posterior is a flat ridge with at least two separated regions, and take is pushed high but not to the ceiling

**Date:** run 2026-12-15 to 2026-12-16 (zebra, 4 ensembles x 28 walkers, 8000 steps, about 1.5 s per likelihood evaluation); written 2026-12-17.

**Question.** For the second site with a birth-cohort likelihood, how well does the MAL-ED Bangladesh cohort (exp102/147 composite likelihood with the PROVIDE two-window VE anchor and an N(0.5, 0.25) prior on course take) pin the 13 natural-history parameters, and are the chains good enough to carry a posterior into a booster forecast? Same design as [exp180](../180_india_cohort_mcmc/README.md) (India). Design and predictions are in `README.md`.

**Result.** **After 8000 steps the chains have not converged: split R-hat is above 1.1 for all 13 parameters (1.5 to 16.1; `log_base_beta` 16.1, `sus_r3` 12.2, `sus_r2` 8.4, `p_symp_order3plus` 4.8) and the effective sample size is only 35 to 59 independent ensemble-mean draws per parameter (integrated autocorrelation time 273 to 454 steps). The log-posterior is flat across the four ensembles (median -210.4 to -211.1, best sample -206.19), so the disagreement is a ridge or separate regions of equal support, not a stuck sampler: ensemble 4 (started from the lowest-likelihood exp102 fit) settles in a region with higher `base_beta`, low `sus_r3` and high `p_symp_order3plus`, while ensembles 1 to 3 sit at the lower `base_beta` bound with high `sus_r3`. Course take is high but not at the ceiling (median 0.874, 90% interval 0.70 to 0.98; best sample 0.985). The summaries below describe where the chains wandered; they are not a usable posterior.**

![Posterior histograms by ensemble (burn-in 50%) with split R-hat in each title, and median log-posterior by ensemble](figures/posterior_flat.png)

Pooled second half of the chains (`outputs/posterior_summary_flat.csv`, gitignored; numbers copied here). `base_beta` is the exponential of the sampled `log_base_beta`. Width is the 90% interval as a share of the parameter's bound range:

| Parameter | Median | 90% interval | Width | R-hat | Exp180 India median (width) |
|---|---|---|---|---|---|
| `base_beta` | 0.086 | 0.053 to 0.51 | 0.48 | **16.1** | 0.20 (0.37) |
| `sus_after_1` | 0.866 | 0.62 to 0.99 | 0.41 | 1.87 | 0.63 (0.79) |
| `sus_r2` | 0.583 | 0.17 to 0.95 | 0.77 | 8.40 | 0.39 (0.88) |
| `sus_r3` | 0.651 | 0.09 to 0.95 | 0.86 | 12.22 | 0.28 (0.85) |
| `log_titer_median` | 1.597 | 1.40 to 2.29 | 0.33 | 1.96 | 1.585 (0.34) |
| `titer_gsd` | 2.350 | 1.40 to 3.40 | 0.91 | 2.24 | 2.31 (0.91) |
| `titer_half_life_days` | 29.6 | 25.4 to 41.7 | 0.36 | 2.18 | 29.0 (0.38) |
| `hill_slope` | 4.80 | 1.85 to 7.69 | 0.90 | 1.51 | 5.17 (0.88) |
| `maternal_efficacy` | 0.591 | 0.507 to 0.832 | 0.66 | 3.24 | 0.567 (0.58) |
| `p_symp_order1` | 0.584 | 0.32 to 0.82 | 0.50 | 1.93 | 0.38 (0.35) |
| `p_symp_order2` | 0.712 | 0.44 to 0.96 | 0.52 | 1.95 | 0.41 (0.77) |
| `p_symp_order3plus` | 0.327 | 0.09 to 0.84 | 0.75 | 4.80 | 0.34 (0.87) |
| `course_take` | 0.874 | 0.70 to 0.98 | 0.36 | 1.84 | 0.69 (0.54) |

(Exp180 column: 8000-step, burn-in 50% analysis in `../180_india_cohort_mcmc/outputs/posterior_summary_flat.csv`; also unconverged, all 13 R-hat above 1.1, largest 4.07.)

![Posterior correlation matrix of the 13 parameters (flat priors, pooled draws)](figures/corr_flat.png)

## Observations

1. **Not converged, and the cause looks structural.** Ensembles 1 to 3 agree on most parameters and ensemble 4 differs on `base_beta`, `sus_r2`, `sus_r3` and `p_symp_order3plus` (histograms), yet all four ensembles have the same median log-posterior (-211.1, -210.5, -210.4, -210.6). The stretch move cannot cross between regions along a curved ridge, so longer runs alone will not fix this (same as exp180 and exp183).
2. **Strong trade-offs along the ridge.** Largest posterior correlations (`outputs/posterior_corr_flat.csv`): `log_base_beta` with `sus_r3` (-0.86) and `sus_r2` (-0.77), and `p_symp_order3plus` with `sus_r2` (-0.57): lower transmission is bought with weaker natural immunity at orders 2 and 3. India has the same pairs, weaker (-0.58, -0.58 in exp180).
3. **`base_beta` piles against its lower bound.** The 2.5% quantile of `log_base_beta` is -2.97 against a bound of log 0.05 = -3.00, and the histograms of ensembles 1 to 3 peak at the bound. The bound, not the likelihood, shapes that parameter in most of the chain.
4. **Course take is high but not at the ceiling.** Median 0.874, 5% to 95% of 0.70 to 0.98, best sample 0.985 (exp147 point fits sit at 0.98). The N(0.5, 0.25) prior is outweighed by the PROVIDE VE anchor. The arc's 0.6 pin lies below the 5% quantile (0.70), so the Bangladesh forecasts at take 0.6 are at odds with the cohort likelihood; [exp187](../187_bangladesh_profile_likelihood_booster_ve/SUMMARY.md) profiles over take (cost of take 0.6: 5.2 log-lik).
5. **`sus_after_1` is high, as predicted** (median 0.866, 5% quantile 0.62) against India's 0.63, and better determined (width 0.41 against 0.79).
6. **What is and is not determined (R-hat poor, so read loosely).** Narrowest (width 0.33 to 0.41): `log_titer_median`, `course_take`, `titer_half_life_days`, `sus_after_1`. Widest (over 0.75): `titer_gsd`, `hill_slope`, `sus_r3`, `sus_r2`, `p_symp_order3plus`, as in India. `log_titer_median` and `titer_half_life_days` pile at their lower bounds (1.40, 25 d), so part of their narrowness is the bounds.
7. **Prediction check (README).** (1) Take median above 0.9: wrong (0.874; direction right, size not). (2) `base_beta` and order-1 P(symptomatic) best determined with width under 0.4, and `sus_r2`, `sus_r3`, order-2/3 P(symptomatic) wide over 0.6: half right. `sus_r2`, `sus_r3`, `p_symp_order3plus` are wide (0.77, 0.86, 0.75); `base_beta` (0.48) and `p_symp_order1` (0.50) are not narrow, `p_symp_order2` is 0.52, and `base_beta` is the least converged parameter. (3) Maternal duration within 30 to 120 d: not testable; the sampler has `maternal_efficacy` (median 0.59, 90% interval 0.51 to 0.83, near its lower bound of 0.5) and no duration parameter. (4) `sus_after_1` median at least 0.7: right (0.866). (5) R-hat above 1.1 for most parameters at 3000 steps, open whether under 1.1 by 8000: not under 1.1, all 13 remain above.

## Acceptance

Not usable as a posterior. Usable as a map of the likelihood: the cohort constrains `sus_after_1` high and take above about 0.7, leaves `sus_r2`, `sus_r3` and `p_symp_order3plus` poorly determined with a strong trade-off with `base_beta`, and has at least two regions of equal support. A forecast from these draws would mix the regions in proportions set by where walkers started, so none was run; Bangladesh booster uncertainty is carried by the profile likelihoods in [exp187](../187_bangladesh_profile_likelihood_booster_ve/SUMMARY.md). Limits (as exp180): composite likelihood (one child contributes to several terms), `m` fixed at 0.43, infnum structure only (Bangladesh was non-identifiable between infnum and age_binned in earlier model selection), flat priors within bounds, `base_beta` lower bound 0.05 that the chains reach.

## Next

- [Done, see `../187_bangladesh_profile_likelihood_booster_ve/SUMMARY.md`]: profile likelihoods over take and the poorly determined parameters with a booster forecast at each point.
- If a posterior is still wanted: a multimodal-capable sampler (nested sampling or parallel tempering) with the `base_beta` lower bound lowered; not started.

## Artifacts

`README.md` (design, predictions). No scripts here: the sampler is `../180_india_cohort_mcmc/mcmc.py` run with `SITE=bangladesh` (also in `../183_india_cohort_mcmc_take_fixed/mcmc.py`); analysis is `../180_india_cohort_mcmc/analyze.py` with `SITEP=bangladesh_` and `OUTBASE` set to this folder. `outputs/chain_bangladesh_flat.npz` (100 MB, 4 x 8000 x 28 x 13, local only, not committed), `outputs/posterior_samples_flat.npy` (thinned pooled draws), `outputs/posterior_summary_flat.csv` and `outputs/posterior_corr_flat.csv` (gitignored, tabulated above); `figures/posterior_flat.png`, `figures/corr_flat.png`.
