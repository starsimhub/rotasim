# dk07 — Alicia's age-binned symptom model on the corrected targets, with comparable evidence

**Parent:** `dk04_india_cohort_corrected_targets`
**Theory:** symptoms depend on age, not infection order (T02, in Alicia's form) vs the order model suffices (T03)
**Expectation:** the age-binned model beats dk04 on log evidence, by an amount near her ~9 log-likelihood units in
India (exp59), and lands close to dk05 and dk06.
**Refuted if:** its log evidence is below dk04's.

**Date:** 2026-12-16, written before any run. Runs in parallel with dk04, dk05, dk06.

## Why

Alicia's age-binned structure beat the infection-order structure by about 9 log-likelihood units in India and 18 in
Bangladesh, from point fits on ODE versions (exp59, exp89, exp122). This gives the comparison as a Bayes factor from
converged posteriors on the corrected targets, against dk04–dk06.

## Change from dk04

P(symptomatic) depends on age band only, not infection order: `p_symp_lt6`, `p_symp_6_11`, `p_symp_12plus` in [0, 1]
replace p_symp_order1–3 (same parameter count). Age bands as in Alicia's age_binned worker (check her exp57/59 code
for the exact bands and apply them identically). Applied in the population model's incidence by age and in the cohort
model (symptom accumulator and detection), with age switches at 6 and 12 months.

**Check:** at p_symp_lt6 = p_symp_6_11 = p_symp_12plus = p and p_symp_order1–3 = p in dk04, the likelihoods are equal
to within 1e-9 at 300 random points.

## Plan

2 replicates × 20,000 particles on Coiled spot; posterior predictive check; Bayes factors against dk04–dk06.
