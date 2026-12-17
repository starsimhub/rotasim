# T04 — The population model's age bins smear the incidence profile flat

**Status:** live (weakened)
**Class:** bug
**Explains:** the flat incidence by age, as an artefact of how the target is computed.
**Reasoning:**
1. Symptomatic incidence by age is computed from the population model's age bins, which children leave at a constant
   rate, so time in "under 6 months" is exponential, not 6 months. [code: `55_india_age_structured_ode/ode_model_age.py`;
   dk02 `fast.py` `model_predict_fast`]
2. Age at first infection comes from the exact-age cohort model instead. [code: cohort_india_infnum_maternal]
3. Smearing could blur an age pattern that the dynamics produce. [evidence: Alicia exp55 Obs 4, exp98]
4. **Prediction:** incidence by exact age from the cohort model is steeper than from the bins at the same parameters.
**Map:** none.
**Also implies:** the ABM (exact ages) fits the Bangladesh peak where the ODE cannot (Alicia exp24/27 vs exp65).
**Model expression:** compute the incidence target from the cohort model's exact ages.
**Test:** at 300 dk03 posterior draws, compare shapes (done 2026-12-16).
**Refuted if:** the exact-age shape matches the binned shape.
**Discriminates from:** T01, T02 (structural, not computational).
**Decision relevance:** medium; it would change every fitted model.
**Cost:** none.
**Proposed belief:** 0.1 — the check gave ratios 6–11/<6 of 1.17 (bins) against 1.21 (exact ages); a small effect at
those parameters, though it could be larger where maternal protection is long (T01's region).
**Belief:** not set
**Evidence:** quick check 2026-12-16 (300 dk03 posterior draws).
**Tested by:** quick check 2026-12-16; to be repeated inside dk05's posterior.
