# Exp 98 — Malawi: population-level (herd-inclusive) vaccine impact + age-shift test

**Question.** What population-level impact does Rotarix (2-dose, 6/10wk)
deliver in Malawi under exp97's VE-constrained ridge, by age bin, across
take, coverage, and FOI — and does the herd-inclusive population model
reproduce Malawi's real post-vaccine age shift, which exp96 Step B's
birth-cohort approximation (no herd effects) failed to reproduce for both
symptom models? Also answers the Bangladesh/India-equivalent question:
is a 75% impact threshold reachable, and in which age bins?

**Plan.**
- New `ode_model_age_vax2dose.py`: the exp62/90/95 population vaccine model
  adapted from 3 doses (Rotavac 6/10/14wk) to 2 doses (Rotarix 6/10wk) —
  3 fine <6m sub-bins and 3 dose levels instead of 4/4; per-dose coverage
  cascade C1=sqrt(C2). Adds SYMPTOMATIC incidence by age (infnum's
  P(symptomatic) depends on infection order, which vaccination advances, so
  symptomatic and all-infection impact can differ).
- **Unvaccinated reference = the same 2-dose model at coverage 0**, not
  `ode_model_age.py`. `validate_reduction.py` found the fine sub-binning
  alone shifts the equilibrium 5-11% vs the base model for Malawi's ridge
  (the 3-dose model shows +4.5% in <6m for Bangladesh's ridge — see Notes).
- Ridges: exp97 infnum (primary) and age_binned (secondary; already known
  unable to reach Malawi's VE target). 6 seeds each.
- Grid: take 0.40-0.98 x coverage {0.40, 0.664, 0.85, 0.89 = Malawi real}
  x FOI {x1.0, x0.85, x0.7}. Runs on zebra.
- Age-shift test: symptomatic case-age proportions at coverage 0.89,
  take 0.6, FOI x1.0 vs reference, against the real shift in positive-case
  proportions (<6m 30.5→10.1%, 6-11m 45.8→44.7%, 12-23m 21.4→39.1%,
  24-36m 2.2→4.9%, ≥36m 0.1→1.2%).

**Success criteria.** Impact surfaces by age bin for both outcome
definitions; required take for 75% where reachable. For the age shift:
does adding herd effects move infnum's prediction toward the real
pattern (mass out of <6m into 12-23m), or does it still fail? A continued
failure under the full population model strengthens exp30's/exp96's
reading that a no-waning vaccine mechanism is structurally insufficient.

**Notes.** The base-vs-vax-model reduction gap also affects
already-reported results: Bangladesh exp90/95 and India exp63/78 computed
VE against `ode_model_age.py`, biasing <6m VE low by roughly 2 points at
VE≈50% (other bins <1 point). Not re-run here; headline conclusions there
are unaffected.
