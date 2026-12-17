# T02 — P(symptomatic) depends on age beyond infection order

**Status:** supported
**Class:** structure
**Explains:** the flat symptomatic incidence by age (as T01), without a maternal mechanism.
**Reasoning:**
1. Young infants have rotavirus diarrhoea less often per infection than older infants, for reasons that need not be
   maternal antibody (gut maturity, breastfeeding, lower viral load). [assumption; Lewnard et al. report P(RVGE | infection)
   rising with age in Vellore; calibration/CLAUDE.md]
2. The infection-order model keys P(symptomatic) only to order, so a 4-month-old's and a 10-month-old's first infections
   are equally symptomatic. [code: dk02 `fast.py` `model_predict_fast`, `cohort_generator`]
3. The 6–11-month bin mixes orders, so order-keyed probabilities cannot single out an age. [evidence: Alicia exp59,
   exp64/65 Observation 2]
4. Alicia's age-binned symptom model beats the order model by about 9 log-likelihood units in India and 18 in
   Bangladesh, mostly through the 6–11-month peak and first-infection timing. [evidence: exp59, exp122]
5. **Prediction:** one multiplier on P(symptomatic) under 6 months (dk06) settles well below 1 (about 0.3–0.5) and
   raises the log evidence by more than 3; the age-binned model (dk07) also beats the order model. Maternal duration stays
   short in both.
**Map:** relies on p_symp_order1 → incidence under 6 m (+0.70 in the dk03 posterior). Predicts p_symp_order2 falls
back below p_symp_order1 once the age multiplier carries the age effect.
**Also implies:** the same age effect in hospital-surveillance case ages (Alicia's Hasso fits favour infnum there,
exp124/132, which is evidence against a strong age effect, or of a different age machinery: exact ages there).
**Model expression:** dk06, P(symptomatic) = p_symp_order × m(age), with m = free under 6 months and 1 above; dk07,
P(symptomatic) by age band only (Alicia's age_binned).
**Test:** dk06 and dk07 against dk04 and dk05 (Bayes factors; posterior predictive incidence by age).
**Refuted if:** dk06's multiplier interval includes 1 and its log evidence gains less than 1 over dk04.
**Discriminates from:** T01 by maternal duration (short here, long under T01); from T03 by the Bayes factor.
**Decision relevance:** high, as T01; but an age effect not tied to antibody would not interact with vaccine timing.
**Cost:** low to moderate: one or three parameters, ~45-minute fits.
**Proposed belief:** 0.35
**Belief:** not set
**Evidence:** Alicia exp59, exp122, exp39/46/47 (only p_symp by age moves both bins); exp145.
**Tested by:** dk06_age_multiplier_lt6, dk07_age_binned_symptoms (2026-12-17)

**Results (2026-12-17):**
- dk06: the multiplier under 6 months is 0.37 [0.16–0.73], +2.3 over dk04; `p_symp_order2` falls below
  `p_symp_order1`; maternal duration stays short. Every directional prediction held; the evidence gain was below
  the +3 predicted.
- dk07 (Alicia's age bands): +7.3 over dk04, with posterior predictive incidence 0.42 / 1.74 / 0.59 against
  0.40 / 1.71 / 0.61 (shape p = 0.62).
  - P(symptomatic) is 0.19 under 6 m, 0.82 at 6–11 m and 0.31 from 12 m, for every order.
  - Steps 2–4 held, and step 4's point-fit result (+9) reproduces as +7.3 with converged posteriors.
- Caveat: p_symp_6_11 presses toward 1. Check the 6–11-month data and detection before reading it as biology.
