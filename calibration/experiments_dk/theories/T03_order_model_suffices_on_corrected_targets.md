# T03 — Once the incidence targets are corrected, the infection-order model is adequate

**Status:** refuted
**Class:** observation
**Explains:** part of dk03's misfit could come from the wrong person-time (local file 1,095 / 1,305 / 1,056 against
Alicia's 1,264 / 1,348 / 2,629 person-months).
**Reasoning:**
1. dk01–dk03 used a local incidence file whose 12–23-month person-time is half what about 200 children contribute;
   Alicia's runs used 2,629. [evidence: her exp148 log-likelihoods reproduce to 0.002 with hers, 2026-12-16]
2. With her targets the observed shape is a peak (0.40 / 1.71 / 0.61 per 100 person-months), not a plateau.
3. The flat model then misses at 12–23 months too, so the misfit is unlikely to vanish; but the posterior moves.
4. **Prediction:** dk04's posterior predictive check still shows the under-6 share too high (p < 0.05 for shape) and
   now the 12–23-month incidence too high; this theory is then refuted.
**Map:** none new.
**Also implies:** dk03's p_symp_order2 > p_symp_order1 persists.
**Model expression:** none; corrected data only.
**Test:** dk04.
**Refuted if:** dk04's posterior predictive p for the incidence shape is below 0.05.
**Discriminates from:** T01 and T02, which need structure.
**Decision relevance:** high only if true.
**Cost:** low.
**Proposed belief:** 0.1
**Belief:** not set
**Evidence:** triage 2026-12-16.
**Tested by:** dk04_india_cohort_corrected_targets (2026-12-17)

**Result (2026-12-17):** refuted by dk04. Shape test p = 0.004, with incidence 0.88 / 0.88 / 0.77 against
0.40 / 1.71 / 0.61; the 6–11-month peak is the main miss. Every step of the chain held, and the prediction that
refutes the theory came true.
