# Exp 160 — Cost of fixing the Mexico City natural history at the literature values

**Date:** 2026-11-19 (set up before any run).

**Question.** Exp159 (`../159_mexico_wide_bounds/SUMMARY.md`, drafted, not yet committed) found the Mexico City cohort far from the Vellore-derived literature values (sigma 1.0 / 0.72 / 0.72 vs 0.61 / 0.48 / 0.33; maternal 48 d vs 180 d). If the natural history were fixed at the literature values, as planned for a Hasso refit, how much worse does the cohort likelihood get when everything else is allowed to re-adjust? A small cost would mean the cohort cannot distinguish the values; a large cost would mean Mexico rejects them.

**Why a refit and not an evaluation.** Evaluating the likelihood at the literature values with the other parameters left at the Mexico best fit would overstate the cost (FOI, symptom and titer parameters were tuned to the other sigma and maternal period). The constrained refit lets them adjust.

**Design.** No priors. Held exactly: sigma = [0.61, 0.48, 0.33] (sus_after_1 = 0.61, sus_r2 = 0.48/0.61, sus_r3 = 0.33/0.48; sigma is a cumulative product, exp54 `sigma_from_params`) and maternal mean duration = 180 d (maternal efficacy is solved for each draw, since duration is linear in it; draws needing efficacy outside [0.2, 0.99] are infeasible). Free: `base_beta`, titer median, titer gsd, titer half-life, hill slope and the symptom parameters. Two variants: **sigmat** (sigma and maternal fixed; symptom parameters free; infnum and age_binned) and **all** (infnum only: also P(symptomatic) fixed at 0.30 / 0.28 / 0.19). Three seeds each (1301–1303). Bounds as exp159. Data, likelihood, birth/death rates as exp156/159.

**Comparison.** Cost = exp159 no-prior best log-likelihood minus the constrained best (same data likelihood, no prior term in either). Reference: infnum −2226.68, age_binned −2220.18.

**Decision rule, fixed before the runs.** Treat the cost as a likelihood-ratio statistic with df = number of quantities fixed (sigma ×3 + maternal = 4 for sigmat; + P(symptomatic) ×3 = 7 for all). Rejection thresholds on the log-likelihood scale (half the chi-square 95% point): **4.74 for 4 df, 7.03 for 7 df**. Cost above the threshold: Mexico rejects fixing those values. Cost below: the cohort cannot distinguish them from its own estimates, so fixing is defensible as an assumption. This is approximate (point fits, parameters on caps, exp159 reference not guaranteed to be the global optimum), so costs within 1 unit of a threshold are reported as borderline.

## Addendum (2026-11-19, before the run): variant `velaz`

**Why.** The literature sigma used above (0.61 / 0.48 / 0.33) is Gladstone 2011 (Vellore). Velazquez 1996 (NEJM), the paper that produced the Mexico City cohort, reports adjusted infection risk ratios of 0.62 / 0.40 / 0.34 after 1, 2, 3 prior infections (abstract; full text not checked), close to the imposed values. The `sigmat` cost of 72.7 sits almost entirely in the first-infection component, which suggests the maternal period rather than sigma. This variant tests that: **sigma fixed at 0.62 / 0.40 / 0.34, maternal duration free**, symptom parameters free, infnum and age_binned, seeds 1301–1303, no priors, same bounds and reference as above.

**Decision rule, fixed before the run.** Df = 3 (sigma only): rejection threshold 3.91 log-lik (half the chi-square 95% point for 3 df). Cost below it: Mexico accepts its own published protection estimates once maternal duration is free, so the 72.7 cost came from the 180 d maternal period. Cost above it: Mexico also rejects the published sigma. Borderline within 1 unit.
