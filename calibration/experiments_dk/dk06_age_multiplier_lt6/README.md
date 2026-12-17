# dk06 — Is an age term on symptoms needed beyond infection order? (one multiplier under 6 months)

**Parent:** `dk04_india_cohort_corrected_targets`
**Theory:** symptoms depend on age beyond infection order (T02) vs the order model suffices (T03)
**Expectation:** the multiplier settles well below 1 (about 0.3–0.5); log evidence exceeds dk04's by more than 3;
p_symp_order2 falls back below p_symp_order1; maternal duration stays short.
**Refuted if:** the multiplier's 90% interval includes 1, or log evidence gains less than 1 over dk04.

**Date:** 2026-12-16, written before any run. Runs in parallel with dk04, dk05, dk07.

## Why

The smallest test of the question in Alicia's intake: whether an age term is needed beyond the canonical
infection-number structure. dk06 is dk04 plus one parameter, so the Bayes factor answers it directly. Chains:
`../theories/T02_symptoms_depend_on_age.md`.

## Change from dk04

`symp_mult_lt6` in [0, 2]: P(symptomatic) = p_symp_order × symp_mult_lt6 under 6 months of age (capped at 1), and
p_symp_order above. Applied in the population model's incidence by age (the <6 m bin) and in the cohort model
(symptom accumulator and detection), which gains an age switch at 6 months beside the one at 12 months.

**Neutral check:** with symp_mult_lt6 = 1 the likelihood equals dk04's to within 1e-9 at 300 random points.

## What each theory predicts

| Readout | T02 | T03 |
|---|---|---|
| symp_mult_lt6 | 0.3–0.5 | ~1 |
| log evidence vs dk04 | > +3 | < +1 |
| p_symp_order2 vs p_symp_order1 | order2 < order1 | unchanged |

## Plan

2 replicates × 20,000 particles on Coiled spot; posterior predictive check; Bayes factors against dk04 and dk05.
