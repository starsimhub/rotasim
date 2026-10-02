# Exp 82 — India: joint natural-history + VE refit, take=0.6 fixed, split-the-difference 6-23m target

**Question.** exp81 adopted take=0.6 (alongside 0.5) as a revised realistic
primary-series-take pin, replacing exp61/77's Nair-matched take=0.74 — but
that was checking the already-fitted (VE-agnostic) natural-history
parameters at a new take value, not a genuine refit. Per AK: it's time to
do the real version — a joint natural-history + direct-VE fit (exact same
method as exp61→77) with `take` FIXED at 0.6, targeting a NEW VE number
that splits the difference between AK's own TN-design estimate (34.9%,
6-23m) and Nair et al.'s equivalent estimate (54%, 6-23m) — **VE target
0.45, wide uncertainty spanning 20-65%** (treated as a 95% CI, same
convention as exp61's Nair-CI-derived sigma: `sigma = (0.65-0.20)/(2*1.96)
= 0.1148`, roughly double exp61's sigma of 0.054).

**This changes TWO things from exp61/77, not just the take value:**
1. `take`: 0.74 → **0.6** (fixed, not free — same reasoning as exp61:
   keeps this a clean extension of exp57's 12-parameter space).
2. **Target age band: 6-11m → 6-23m.** exp61/77 targeted Nair's 6-11m
   test-negative VE specifically. AK's own TN estimate and the "Nair
   54%" comparator here are both 6-23m, a wider and more policy-relevant
   band (matches the `6-23m (pop-weighted)` rollup already used
   throughout exp68-81's booster/impact figures). Needs a new
   `symp_rate_6_23m` analog of exp61's `symp_rate_6_11m` (cumulative
   symptomatic infections from age 6mo to 24mo instead of 6mo to 12mo),
   otherwise identical mechanism (dose-based Rotavac 3-dose cohort model,
   `foi_eq` shared with the natural-history fit, no herd effect — same
   TND-equivalent direct-VE quantity as before).

**Plan.** Exact reproduction of exp61/77's joint-fit method (composite
natural-history log-likelihood + one Gaussian VE term,
`ll += -0.5*((VE_model(take=0.6, age=6-23m) - 0.45) / 0.1148)**2`), same 6
seeds as exp58/61/74/77, `differential_evolution` per seed. Report: the
joint-best natural-history-only component (vs. exp74's -264.7 to -265.2
range, to check how much fit is sacrificed), the `sus_r2`/`sus_r3` ranges
across seeds (vs. exp74 unconstrained and exp77's Nair-6-11m-constrained
ranges), and whether `VE_model` lands on target.

**Expected outcome to watch for, not assumed:** exp77 already found
Nair's TIGHTER sigma (0.054) only narrows `sus_r2` ~2x (not exp61's
originally-reported ~6x). This experiment's sigma is roughly double
exp77's (0.1148) — a MUCH looser target — so `sus_r2` narrowing here
could plausibly be weaker still, or even negligible. That would itself be
an informative (if less exciting) result: it would mean the wider,
more-defensible uncertainty on AK's real-world VE evidence doesn't buy
much identifiability, separate from the question of whether 0.45 is the
right central value.

**Success criteria.** A direct comparison table against exp74
(unconstrained) and exp77 (Nair-6-11m-constrained, take=0.74) showing:
natural-history logL cost, `sus_r2` range, `sus_r3` range, and achieved
`VE_model`. If the joint fit converges cleanly and doesn't sacrifice
natural-history fit, proceed (per AK's plan) to re-simulate updated-
primary-series/booster impacts under this jointly-fit ridge.
