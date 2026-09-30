# Exp 81 — India: primary-series improvement vs. booster, by coverage

**Question.** Two related follow-ups to exp79/exp80, bundled because AK
wants to compare them side by side: (1) exp80's booster grid swept
primary-series `take` over 0.40/0.50/0.60 (exp68's original "realistic
range"), but exp61/77's VE-constrained fit found `take=0.74` is the value
that matches Nair et al.'s directly-measured 6-11m test-negative VE
(0.59±0.054) — what does the booster's incremental impact look like at
that Nair-matched take specifically, rather than averaged over the older,
lower sweep? (2) Separately, and without a booster at all: as primary-series
`take` alone improves from 0.6 to 0.95, how much impact is bought, broken
out by age group AND by coverage (extending exp79's single-coverage
(66.4%) view to all three coverage levels exp60-63's convention uses)?

**Plan.**
- (a) New booster simulations: byte-for-byte reuse of `ode_model_age_booster.py`
  (unchanged from exp68/80) with primary-series `take` FIXED at 0.74,
  booster `take` swept 0.75-0.95, timing 6mo/9mo, coverage swept
  0.40/0.664/0.85 (shared between primary and booster, as in exp68/80),
  same 6-seed corrected ridge (exp74's `seed_runs.jsonl`). Also compute
  the no-booster reference at take=0.74 across the same 3 coverage levels.
  Reuses exp80's already-computed `unvax_raw.jsonl` unchanged (the
  unvaccinated baseline doesn't depend on take/booster, only on seed
  params, so no need to recompute it).
- (b) Pure post-processing, no new simulations: primary-series-only impact
  vs. take across take=0.6-0.95 (already an exact grid in exp78's
  `vax_raw.jsonl` — 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95 are all
  present), faceted across all 3 coverage levels and the 5 age bins +
  `<2y`/population-wide aggregates — extending exp79's approach (which
  only showed coverage=0.664) to show how coverage interacts with the
  primary-series-take lever.

**Success criteria.** Two figures that let AK compare the two levers
directly: (1) booster incremental impact by age bin and coverage, at the
Nair-matched primary take; (2) primary-series-only impact vs. take
(0.6-0.95) by age bin, faceted by coverage — so "how much would a better
primary series alone buy, at today's coverage vs. higher coverage" sits
next to "how much does adding a booster buy, at the Nair-matched take."
