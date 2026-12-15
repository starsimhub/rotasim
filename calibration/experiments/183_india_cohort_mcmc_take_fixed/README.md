# Exp 183 — India cohort MCMC with course take fixed at 0.6

**Date:** 2026-12-15 (written before any run).

**Question.** [Exp180](../180_india_cohort_mcmc/README.md) sampled course take as a free parameter (90% interval about 0.48-0.91, median 0.69), but every booster forecast pins it at 0.6 (exp176, exp181). Each posterior draw's natural-immunity parameters were therefore fitted to the Tamil Nadu VE anchor at a different take than the forecast uses, so draws do not reproduce the anchor in the forecast. With take fixed at 0.6 (independent Rotarix/Rotavac seroconversion evidence, the arc's pin), does the cohort likelihood pin the remaining natural-history parameters better, do the chains converge, and does the posterior carry a forecast that is consistent with the anchor?

**Design.** Exp180's likelihood and sampler (`../180_india_cohort_mcmc/mcmc.py`, copied here as `mcmc.py` with one change: the take dimension is held at `FIXTAKE`, 0.6, so 12 parameters are sampled and the stretch-move factor uses 12 dimensions). Flat priors on the other 12 parameters, four ensembles of 28 walkers from the same starts, 8000 steps, resumable. The N(0.5, 0.25) take prior inside `composite_logL` becomes a constant. Take is the only parameter fixed: it is the only one with independent external evidence that the forecasts already use. The poorly identified natural-immunity, symptomatic-fraction and maternal-antibody parameters are NOT fixed, because they are what the forecast uncertainty comes from; fixing them at a point value would remove exactly the uncertainty this arc is meant to measure. Sensitivity to the take value (fixed at 0.5 and 0.75) is a possible follow-up, not part of this run.

**Predictions (before running).**
1. Convergence improves but is not clean: the largest split R-hat falls from 3.9 (exp180 at step 6126) to under 2, and fewer than half of the parameters reach R-hat under 1.1.
2. `sus_r2`, `sus_r3` and `p_symp_order3plus` stay wide (90% interval over 0.6 of their bound range); take no longer absorbing the anchor does not identify them.
3. `log_base_beta` and `sus_after_1` narrow most (90% width down by at least 20% against exp180).
4. The median log-posterior is within 3 of exp180's (about -278.4) because take 0.6 lies inside exp180's take interval.

**Next.** If R-hat is acceptable, rerun the exp181 booster forecast on these draws (take 0.6 consistent with the fit) and compare its VE spread with the take-free forecast. If not, treat the posterior as non-identified at this likelihood and report the booster forecast as a range over fits.

**Caveats.** Same as exp180: composite likelihood (the same child can contribute to several terms, so overconfident), m = 0.43, one structure (infnum), India only.
