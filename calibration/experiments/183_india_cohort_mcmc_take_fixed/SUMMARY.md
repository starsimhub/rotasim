# Exp 183 — India cohort MCMC with course take fixed at 0.6: convergence improves but is still poor, and fixing take does not narrow the parameters that matter

**Date:** run 2026-12-15 to 2026-12-16 (zebra, 4 ensembles x 28 walkers, 8000 steps, about 7.5 s per step); written 2026-12-17.

**Question.** [Exp180](../180_india_cohort_mcmc/README.md) sampled course take (median 0.69, 90% interval 0.48 to 0.90) but every booster forecast pins it at 0.6, so posterior draws do not reproduce the Tamil Nadu anchor at the take the forecast uses. With take fixed at 0.6 (the arc's pin), does the cohort likelihood pin the other 12 natural-history parameters better, do the chains converge, and is the posterior fit to forecast at consistent take? Design and predictions are in `README.md`.

**Result.** **Fixing take does not fix the sampling problem. Split R-hat is above 1.1 for all 12 sampled parameters (1.24 to 2.06; largest `sus_after_1` 2.06, then `maternal_efficacy` 1.94 and `sus_r2` 1.93), against 1.24 to 4.07 in exp180 at the same 8000 steps. Autocorrelation times are 252 to 504 steps (effective sample 32 to 63). Median log-posterior is -278.2 (best sample -274.18), within 0.4 of exp180's -278.6, so fixing take costs nothing in fit. The parameters that drive the booster forecast stay wide (90% interval over 0.8 of the bound range for `sus_after_1`, `sus_r2`, `sus_r3`, `p_symp_order3plus`), and `sus_after_1` does not narrow at all (0.80 against 0.79).**

![Posterior histograms by ensemble (burn-in 50%) with split R-hat in each title, and median log-posterior by ensemble](figures/posterior_flat.png)

Pooled second half of the chains (`outputs/posterior_summary_flat.csv`, gitignored; numbers copied). `base_beta` is the exponential of the sampled `log_base_beta`; width is the 90% interval as a share of the bound range; the exp180 column is the same analysis of the 8000-step take-free chains:

| Parameter | Median | 90% interval | Width | R-hat | Exp180 median (width, R-hat) |
|---|---|---|---|---|---|
| `base_beta` | 0.223 | 0.087 to 0.40 | 0.32 | 1.24 | 0.20 (0.37, 2.75) |
| `sus_after_1` | 0.626 | 0.24 to 0.96 | 0.80 | 2.06 | 0.63 (0.79, 2.52) |
| `sus_r2` | 0.329 | 0.04 to 0.88 | 0.84 | 1.93 | 0.39 (0.88, 1.24) |
| `sus_r3` | 0.254 | 0.02 to 0.82 | 0.80 | 1.64 | 0.28 (0.85, 4.07) |
| `log_titer_median` | 1.599 | 1.40 to 2.28 | 0.32 | 1.44 | 1.585 (0.34, 2.44) |
| `titer_gsd` | 2.495 | 1.42 to 3.41 | 0.90 | 1.37 | 2.31 (0.91, 1.35) |
| `titer_half_life_days` | 28.7 | 25.2 to 43.8 | 0.41 | 1.75 | 29.0 (0.38, 1.53) |
| `hill_slope` | 4.63 | 1.82 to 7.67 | 0.90 | 1.37 | 5.17 (0.88, 1.99) |
| `maternal_efficacy` | 0.561 | 0.505 to 0.757 | 0.52 | 1.94 | 0.567 (0.58, 2.15) |
| `p_symp_order1` | 0.401 | 0.28 to 0.57 | 0.29 | 1.66 | 0.38 (0.35, 1.84) |
| `p_symp_order2` | 0.325 | 0.10 to 0.81 | 0.71 | 1.67 | 0.41 (0.77, 1.81) |
| `p_symp_order3plus` | 0.324 | 0.03 to 0.88 | 0.86 | 1.30 | 0.34 (0.87, 1.69) |
| `course_take` | 0.6 (fixed) | | 0 | | 0.69 (0.54, 1.72) |

(The `course_take` row in `posterior_summary_flat.csv` shows R-hat 1.00 and autocorrelation time 4000 only because the dimension is constant; not a convergence statistic.)

![Posterior correlation matrix of the 13 parameters (take fixed, flat priors, pooled draws)](figures/corr_flat.png)

## Observations

1. **Convergence improves, but not enough.** All 12 sampled parameters stay above R-hat 1.1; the best are `base_beta` 1.24 and `p_symp_order3plus` 1.30. The largest R-hat falls from 4.07 (exp180, 8000 steps) to 2.06. Median log-posterior by ensemble is -278.4, -277.9, -278.1, -278.3, so the ensembles have the same support and the remaining disagreement is position along a flat ridge.
2. **Taking away the take degeneracy changes the geometry, not the width.** The strongest correlations are now `sus_after_1` with `p_symp_order2` (-0.70), `base_beta` with `sus_r3` (-0.59) and with `sus_r2` (-0.56). In exp180 the leading pairs were `base_beta` with `sus_r2` and `sus_r3` (-0.58 each), `sus_after_1` with `p_symp_order2` (-0.52), and `p_symp_order2` with take (0.42). Without take, `sus_after_1` and `p_symp_order2` take over: a higher first-infection protection is traded against the symptomatic fraction at the second infection.
3. **The booster-relevant parameters stay wide.** `sus_r2` (90% interval 0.04 to 0.88), `sus_r3` (0.02 to 0.82), `p_symp_order3plus` (0.03 to 0.88) and `sus_after_1` (0.24 to 0.96) cover most of their ranges; `titer_gsd` and `hill_slope` are at 0.9 of their bound range. The best sample (`sus_r2` 0.07, `sus_r3` 0.62, `p_symp_order3plus` 0.79) differs from the medians (0.33, 0.25, 0.32), another sign of a multimodal or curved ridge.
4. **What narrows.** `base_beta` (width 0.32 against 0.37), `p_symp_order1` (0.29 against 0.35) and `maternal_efficacy` (0.52 against 0.58, still near its lower bound 0.5). Others do not change by more than 0.06, except `sus_r2` and `sus_r3` which narrow slightly (0.88 to 0.84, 0.85 to 0.80).
5. **Fixing take does not change the fit.** Median log-posterior -278.2 against -278.6; best sample -274.18 against -274.44. Take 0.6 lies inside exp180's take interval and the cohort data do not object to it.
6. **Prediction check (README).** (1) Largest R-hat falls under 2 and fewer than half of the parameters reach under 1.1: half right. The largest R-hat is 2.06 (just over 2); none of the 12 sampled parameters is under 1.1. (2) `sus_r2`, `sus_r3`, `p_symp_order3plus` stay wide (over 0.6): right (0.84, 0.80, 0.86). (3) `log_base_beta` and `sus_after_1` narrow by at least 20% against exp180: wrong (-12% and +1%). (4) Median log-posterior within 3 of exp180's: right (-278.2 against -278.6).

## Acceptance

Not usable as a posterior, for the same reason as exp180: unconverged chains on a flat ridge. Usable as evidence on two points: take fixed at 0.6 costs no fit, so the arc's pin is consistent with the India cohort; and the parameters the booster forecast depends on (`sus_after_1`, `sus_r2`, `sus_r3`, `p_symp_order2`, `p_symp_order3plus`) are not identified by the cohort even with take removed. The booster forecast from these draws was not run: with all R-hat above 1.1 the draws would carry the walkers' starting points. The forecast uncertainty is instead carried by profile likelihoods ([exp184](../184_india_profile_likelihood_booster_ve/SUMMARY.md)). Limits (as exp180): composite likelihood, `m` fixed at 0.43, one structure (infnum), India only, flat priors, take fixed at a single value.

## Next

- [Done] Forecast uncertainty from profile likelihoods rather than the posterior: [exp184](../184_india_profile_likelihood_booster_ve/SUMMARY.md) (India), [exp187](../187_bangladesh_profile_likelihood_booster_ve/SUMMARY.md), [exp188](../188_malawi_profile_likelihood_booster_ve/SUMMARY.md).
- If a posterior is still needed: nested sampling or parallel tempering with take fixed at 0.6; not started.

## Artifacts

`README.md` (design, predictions), `mcmc.py` (copy of exp180's with `FIXTAKE` and the 12-dimension stretch factor; also supports `SITE=bangladesh` and is imported by exp184, exp187), `outputs/chain_flat.npz` (100 MB, 4 x 8000 x 28 x 13, local only, not committed), `outputs/posterior_samples_flat.npy` (thinned pooled draws), `outputs/posterior_summary_flat.csv` and `outputs/posterior_corr_flat.csv` (gitignored, tabulated above); `figures/posterior_flat.png`, `figures/corr_flat.png`.
