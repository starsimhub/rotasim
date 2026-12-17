# Exp 187 — Bangladesh profile likelihoods and booster VE along them

**Date:** 2026-12-16 (written before any run).

**Question.** [Exp184](../184_india_profile_likelihood_booster_ve/README.md) showed that for India the cohort likelihood is flat along `sus_after_1`, `sus_r2`, `sus_r3` and `p_symp_order2`, while the 2036 booster VE (no decline) moves 24-33 points along each. [Exp176](../176_cross_site_booster_synthesis/SUMMARY.md) gave Bangladesh the lowest booster VE when the decline slows (57% slow, 55% none, range 38-78% over fits). Is Bangladesh's lower VE robust to the unidentified natural-history parameters, or can parameter uncertainty on its own bring it to India's level (or well below)?

**Design.** Same as exp184 with the Bangladesh likelihood: the exp102/147 `bd_infnum_freetake` composite likelihood (MAL-ED incidence by age, repeat fraction, first-infection times, PROVIDE two-window VE anchor; `../180_india_cohort_mcmc/mcmc.py` with `SITE=bangladesh`, about 1.5 s per evaluation) at **course take 0.6** (the forecast pin). For each of `sus_after_1`, `sus_r2`, `sus_r3` and `p_symp_order2`, 7 grid values across the parameter bounds; the other 11 parameters refitted by differential evolution (40 iterations, population 15 per dimension, warm start at the best sample of the exp182 chains, no polish); then the exp181-style booster forecast (site `bangladesh`: doses 6 and 10 weeks, 2035 booster, take 0.85, fast / slow / no decline). 28 refits and 84 forecasts. `profile_fit.py`, `run_forecast.py`, `analyze.py`, copied from exp184 with a `SITE` switch.

**Predictions (before running).**
1. The profile log-likelihood stays within 2 of the best over at least 5 of 7 grid values for `sus_r2`, `sus_r3` and `p_symp_order2`; `sus_after_1` is better determined than in India (exp182 chain: median 0.87, 90% interval 0.57-0.99), with at most 4 of 7 grid values within 2 (the low end, below about 0.5, is excluded).
2. Fixing take at 0.6 costs at least 5 log-likelihood against the take-free best, because the PROVIDE anchor needs take near 0.98 (exp147).
3. The refitted PROVIDE anchor VE stays below its target along every profile (year 1 below 0.489, year 2 below 0.426 at all 28 points).
4. The 2036 booster VE under no decline varies along each profile by at least 15 points, as in India, and the median over the 28 points is below 55% (India's was 62%).
5. At most 20% of the 28 points reach 75% under no decline, and at least 70% reach it under fast decline.

**Stage 0 (added before any run): a take profile.** The best exp182 chain sample has take 0.985, and fixing take at 0.6 may cost a lot. Before the profiles, refit all 12 other parameters with take fixed at 0.6, 0.75, 0.9 and 0.985 (differential evolution from the best sample, as above), run the forecast at each take (fit and forecast use the same take), and record the cohort log-likelihood, the PROVIDE anchor VE and the 2036 booster VE. Predictions: the log-likelihood cost against the best falls monotonically as take rises, is at least 5 at 0.6 and under 2 at 0.9; the 2036 booster VE (no decline) rises by at least 10 points between take 0.6 and 0.9. If the cost at 0.6 is above 5, the profiles are repeated at take 0.9 for `sus_after_1` and `sus_r2` (five grid points each).

**Caveats.** Same as exp184: one site and structure (infnum), 40 DE iterations may not converge, one forecast seed; and Bangladesh adds the take conflict above (take fixed at 0.6 while the likelihood prefers higher), so the profiles are conditional on a take the cohort fit disfavours. The forecast uses the cohort-fitted `base_beta` as the 2022 force of infection.

**Run plan.** Runs on zebra (about 2 hours with four parallel streams of 36 workers, plus about 10 minutes for forecasts) once cores are free; scripts to be copied from exp184 after the India refits (exp185) finish.
