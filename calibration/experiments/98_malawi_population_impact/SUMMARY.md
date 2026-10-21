# Exp 98 — Summary

**Result.** 1,908 population-model runs on zebra (57s). Population-level
impact in Malawi is low under both symptom models, a 75% <2y target is
unreachable everywhere on the grid, and the herd-inclusive model still
fails to reproduce the real post-vaccine age shift. The `infnum` result is
dominated by a model artifact (below).

![<2y symptomatic VE vs take, by coverage](figures/ve_lt2y_by_coverage.png)

## Impact at the Malawi-realistic point (take 0.6, coverage 0.89, FOI x1.0)

Median [min, max] across 6 seeds, VE vs the same-structure coverage-0 reference:

| | <6m | 6-11m | 12-23m | 24-35m | 36m+ | **<2y** |
|---|---|---|---|---|---|---|
| infnum, symptomatic | 10 [10,23] | 35 [34,37] | 33 [31,35] | 26 [24,30] | 11 [10,19] | **26 [25,32]** |
| infnum, all-infection | 25 [19,26] | 27 [20,28] | 24 [18,25] | 19 [15,19] | 4 [3,18] | 25 [19,25] |
| age_binned (symp = all) | 16 | 15 | 10 | 4 | 4 | **14 [13,15]** |

**Ceiling** (take 0.98, coverage 0.89): <2y symptomatic VE infnum median 43%
(max 47%; 44%/51% at FOI x0.7), age_binned 22%. No seed reaches 75% in <2y
at any take, coverage, or FOI tested — a lower ceiling than Bangladesh
(exp90/95) or India (exp63/78), where child-age bins could reach 75% at high
coverage/take.

## Age-shift test — herd effects don't fix it

![Age shift: model vs real](figures/age_shift_population_model.png)

Change in share of symptomatic cases, pre→post:

| | <6m | 6-11m | 12-23m | 24-35m | 36m+ |
|---|---|---|---|---|---|
| Malawi real | **−20.3** | −1.1 | **+17.7** | +2.7 | +1.1 |
| infnum | +6.1 | −4.3 | −2.5 | 0.0 | +0.6 |
| age_binned | −1.2 | −0.9 | +0.7 | +0.8 | +0.6 |

`age_binned` moves in roughly the right direction but at under a tenth of the
real magnitude; `infnum` moves the wrong way. This is now the third
independent result (UK exp30; Malawi exp96 Step B birth-cohort
approximation; this herd-inclusive model) that a no-waning vaccine
mechanism cannot produce the observed shift.

Resolution caveat: the population model's own pre-vaccine case-age
distribution matches the data less well than the cohort model used for
fitting (infnum pre shares <6m 30.6 / 6-11m 32.7 / 12-23m 25.3 / 24-35m 8.0 /
36m+ 3.3 vs real 30.5 / 45.8 / 21.4 / 2.2 / 0.1) — coarse exponential aging
within bins smears ages. The real shift (±18-20 points) is far larger than
anything the models produce (≤6 points), so this caveat doesn't change the
conclusion.

## The infnum artifact — vaccination makes first infections MORE symptomatic

Every infnum seed's fitted symptom pattern is strongly non-monotone in
infection order: order-1 ≈ 0.03-0.06, **order-2 ≈ 0.66-1.0**, order-3+ ≈
0.00-0.05. In this model a successful vaccine dose advances the same
infection-order counter that indexes P(symptomatic). So a vaccinated
infant's first natural infection is scored at the order-2 probability
(~0.9) instead of order-1 (~0.05) — the vaccine makes the first infection
~15-20x more likely to be symptomatic. This is why infnum's <6m symptomatic
VE (10%) sits far below its all-infection VE (25%), and why infnum moves
case mass *into* <6m. It's biologically backwards (the classic
natural-history finding is that later infections are milder, not more
severe) and it makes infnum's symptomatic impact numbers untrustworthy as
they stand. The all-infection rows avoid this artifact.

Exp97's direct-VE fit (cohort, 10wk-12mo) still landed near 45-50% because
that window is mostly past the youngest ages where order-1 infections
dominate; the artifact concentrates in early infancy.

Bangladesh's infnum fits are also non-monotone (exp65: order-2 ≈ 0.73-0.90
vs order-1 ≈ 0.38), less extreme than Malawi's but in the same direction —
its infnum VE/impact results may carry a milder version of this effect.

## Notes

- Unvaccinated reference is the 2-dose model at coverage 0
  (`validate_reduction.py`: the fine-bin structure alone shifts Malawi's
  equilibrium 5-11% vs `ode_model_age.py`). The 3-dose model used for
  Bangladesh exp90/95 and India exp63/78 shows the same effect at +4.5% in
  <6m, other bins <1%, biasing those runs' <6m VE low by ~2 points at
  VE≈50%. Not re-run.
- Coverage cascade C1=sqrt(C2) under the independence assumption, same as
  the 3-dose model.

## Next

Before the booster model: decide how to handle the infnum artifact.
Options: (a) refit infnum with P(symptomatic) constrained non-increasing
in order; (b) decouple the vaccine from the symptom-order counter (dose
advances susceptibility order only); (c) report all-infection impact as
primary for infnum. Then build the 2-dose booster model.

## Addendum (2026-10-21): reconciling exp97's ~45% direct VE with exp98's ~26%

Cohort model, exp97 infnum seeds, one change at a time (medians):
exp97's estimand (direct, coverage 1.0, 10wk-12mo) 44.7% → window 0-24mo
38.2% → coverage 0.89 (no herd) 34.0% → exp98 population model ~26%. About
half the gap is estimand (age window, coverage); the rest is the population
model's coarse exponential-aging bins (its pre-vaccine distribution
underweights 6-11mo, where VE is highest). Herd and aging not separately
isolated.

Per-age direct VE in exp97's own cohort fit: **<6m −27%**, 6-11m 66%,
12-23m 70%. exp97's match to Madhi's 49.4% was an average of negative
early-infancy VE (the order-2 symptom artifact) and strongly positive VE
after 6mo — right aggregate number, wrong age profile. Real data show a
large infant reduction (<6m case share −20 pts). Motivates exp99.
