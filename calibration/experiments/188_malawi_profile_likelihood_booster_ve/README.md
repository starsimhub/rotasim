# Exp 188 — Malawi profile likelihoods and booster VE along them

**Date:** 2026-12-16 (written before any run).

**Question.** [Exp184](../184_india_profile_likelihood_booster_ve/README.md) showed that the India booster VE moves 24-33 points along the profile of each poorly identified natural-history parameter. [Exp176](../176_cross_site_booster_synthesis/SUMMARY.md) argued that Malawi's lower booster VE comes from the maternal-take assumption, not natural immunity (swapping natural-immunity parameters never raised Malawi's no-decline VE, -12 to +1 points). Does the Malawi booster VE depend on the same unidentified parameters as India's, or is it insensitive to them?

**Design.** The exp174 Malawi `infnum` "wide" fit (cap 30 on `base_beta`; `../174_hasso_infnum_beta_cap30/outputs/fits_malawi_infnum_wide.jsonl`) is the warm start. Objective: exp172/174 `composite_logL` (Hasso hospital case-age shape, ITS under-1 VE anchor and Madhi 3-dose VE anchor; no cohort likelihood; m = 0.43; course take fixed at 0.6; about 14 s per evaluation). For each of `sus_after_1`, `sus_r2`, `sus_r3` and `p_symp_order2` (order-2 multiplier), **5 grid points** (indices 0, 1, 3, 5, 6 of a 7-point grid across the parameter bounds), the other 11 parameters refitted by differential evolution (30 iterations, population 8 per dimension, no polish), then the exp179 baseline forecast (schedule S0, pin B: identical to the exp176 Malawi runs; 2035 booster, take 0.85; fast -4.29%/yr, slow -1.45%/yr, none). 20 refits and 60 forecasts. `profile_fit.py`, `run_forecast.py`, `analyze.py`.

**Predictions (before running).**
1. The profile log-likelihood stays within 2 of the best at at least 4 of 5 grid points for `sus_r2`, `sus_r3` and `p_symp_order2`; `sus_after_1` is the best determined (the ITS and Madhi anchors constrain it).
2. The ITS under-1 VE stays below the 0.25-0.47 band (as in exp172/174: 0.21-0.23) at no fewer than 80% of the 20 points.
3. The 2036 booster VE under no decline varies by at least 10 points along each profile but by less than the 24-33 points of India (under 20 points), because the Malawi ceiling is set by take and maternal protection.
4. The median 2036 VE over the 20 points under no decline is below 60% and no point reaches 75%; under fast decline between 20% and 80% of points reach 75% (the exp176 median was 72%).

**Caveats.** Hospital case-age shape and two VE anchors constrain Malawi much less directly than a birth cohort constrains India; one structure (infnum) and one warm start; only 5 of 7 grid points and 30 DE iterations (each evaluation is expensive), so some refits may be short of their optimum; Malawi decline rates are the AFRO core -4.29%/yr for "fast"; m fixed at 0.43.

**Run plan.** Zebra, queued behind the Bangladesh run (exp187): four streams of 36 workers, about 17 minutes per refit, about 1.5-2 hours for the profiles and 10 minutes for forecasts.
