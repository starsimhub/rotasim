# dk05 — Does maternal antibody soften disease rather than only block infection?

**Parent:** `dk04_india_cohort_corrected_targets`
**Theory:** maternal antibody softens disease (T01) vs symptoms depend on age, not antibody (T02) vs the order model
suffices (T03)
**Expectation:** the maternal mean duration lengthens from about a month to several months; the share of incidence
under 6 months falls toward the data (15%); p_symp_order2 falls below p_symp_order1; the first-infection fit holds;
log evidence exceeds dk04's by more than 3.
**Refuted if:** log evidence within 1 of dk04's, or the symptom-reduction parameter's posterior includes 0 with the
incidence shape unchanged.

**Date:** 2026-12-16, written before any run. Runs in parallel with dk04, dk06, dk07 (same code base, data, prior).

## The misfit and why the fit reaches for its parameters

The model's symptomatic incidence is nearly flat by age (dk03: 31% of the incidence rate under 6 months; data 15%),
while age at first infection fits. Maternal protection is the main lever that steepens the profile, but in this
model it blocks infection completely, so lengthening it delays first infection, which the data rule out; the fit
shortens it to the minimum. It then makes second infections more symptomatic than first ones (p_symp_order2 near 1),
because second infections are older on average. Full chains: `../theories/T01_maternal_antibody_attenuates_disease.md`.

## Change from dk04

Two parameters, in both the population (phase 1) and cohort (phase 2) models, including the vaccinated maternal
tracks:
- `mat_inf_protect` in [0, 1]: protection against infection during the maternal period (infection at
  (1 − mat_inf_protect) × λ × σ0). 1 = dk04 (complete block).
- `mat_symp_reduce` in [0, 1]: an infection during the maternal period is symptomatic with probability
  p_symp_order1 × (1 − mat_symp_reduce), and is detected accordingly.
An infected infant leaves the maternal stages into the first-infection course (order 0 → order 1), as after a
first infection.

**Neutral check:** with mat_inf_protect = 1 the likelihood equals dk04's to within 1e-9 at 300 random points.

## What each theory predicts

| Readout | T01 | T02 | T03 |
|---|---|---|---|
| maternal mean duration | lengthens to months | stays ~1 month | stays ~1 month |
| mat_symp_reduce | well above 0 | ~0 or unidentified | ~0 |
| share of incidence < 6 m | falls toward 15% | unchanged here | unchanged |
| p_symp_order2 vs p_symp_order1 | order2 < order1 | order2 > order1 | order2 > order1 |
| log evidence vs dk04 | > +3 | < +1 | < +1 |

## Plan

2 replicates × 20,000 particles on Coiled spot; posterior predictive check as dk04; Bayes factor against dk04.
