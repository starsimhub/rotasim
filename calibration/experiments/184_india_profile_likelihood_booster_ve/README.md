# Exp 184 — India profile likelihoods and booster VE along them

**Date:** 2026-12-15 (written before any run).

**Question.** The booster forecast for India has a stable centre (median 2036 under-2 VE 89 / 78 / 75% under fast / slow / no decline, from both point fits in [exp176](../176_cross_site_booster_synthesis/SUMMARY.md) and the 60 posterior draws of [exp181](../181_india_posterior_booster_forecast/README.md)), but a wide spread across posterior draws (5-95%: 52-91% under no decline), correlated with `sus_after_1`, `sus_r2`, `sus_r3`, `p_symp_order2` and `base_beta`. Is that spread real, i.e. does the booster VE change along the likelihood profile of each poorly identified parameter once the other parameters are refitted to the data? Or do the other parameters compensate along the ridge and keep the forecast fixed, as the point-fit medians suggest?

**Design.** Course take fixed at 0.6 (as in [exp183](../183_india_cohort_mcmc_take_fixed/README.md) and every forecast). For each of `sus_after_1`, `sus_r2`, `sus_r3` and `p_symp_order2`, a grid of 7 values across the parameter's bound; at each, the other 11 parameters are refitted by differential evolution (population warm-started around the best sample of the exp180 flat chains, `outputs/map_start.json`, 40 iterations, no polish; objective = exp148 `composite_logL`, which includes the Tamil Nadu VE anchor). Each refit then gets the exp181 booster forecast (2035 booster, 9-month schedule, course take 0.6, fast / slow / no decline, one seed). 28 refits. `profile_fit.py` (refits), `run_forecast.py` (forecasts), `analyze.py` (tables, figure).

**Predictions (before running).**
1. The profile log-likelihood stays within 2 of the best fit over at least 5 of 7 grid values for `sus_r2`, `sus_r3`, `p_symp_order2` and `sus_after_1` (flat, as the chain envelope of exp180 suggests); `sus_after_1` falls off at its low end (below 0.25).
2. Along each profile the refitted Tamil Nadu anchor VE stays within 0.355 +/- 0.07 (other parameters compensate to keep the anchor).
3. The 2036 booster VE under no decline changes by at least 10 points along the `sus_r2` and `sus_after_1` profiles and by less along `sus_r3` and `p_symp_order2`; the order, from largest to smallest range: `sus_r2`, `sus_after_1`, `p_symp_order2`, `sus_r3`.
4. The range along any single profile is smaller than the 39-point spread across posterior draws (52-91%), because one parameter at a time leaves the others compensating. If any single profile spans more than 30 points the spread is driven by that parameter alone.
5. The booster VE differences between fast and no decline are preserved along every profile (the ordering fast above slow above none holds at every grid value).

**Caveats.** One structure (infnum), India only, Vellore cohort used as the India force of infection; DE refits are point searches that can miss better optima, so a profile that looks flat may be a search artefact (the log-likelihood at the grid point is compared with exp180's best sample, log-posterior about -274.6, not a true global maximum); 40 DE iterations may not converge; one forecast seed per refit; take 0.6 not varied here.
