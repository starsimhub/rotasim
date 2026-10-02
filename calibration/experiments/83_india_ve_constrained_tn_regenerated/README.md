# Exp 83 — India: joint natural-history + VE refit, take=0.6 fixed, AK's own regenerated TN estimate (not split-the-difference)

**Question.** exp82 split the difference between AK's TN estimate (34.9%)
and Nair's (54%), using a wide 20-65% band — and found that hedge barely
narrows `sus_r2`/`sus_r3` at all. Per AK: while waiting to hear back from
EDGE on how they weigh the two estimates, AK trusts their own TN result
more (Nair's design may have cherry-picked participants in a way that
biased VE high) and has REGENERATED a tighter estimate: **VE=35.5%, 95%
CI 28.1-42.2%** (6-23m test-negative design). This is numerically close to
exp82's AK-side anchor (34.9%) but with a much tighter, single-estimate CI
(sigma=0.036, TIGHTER than even Nair's original 0.054) rather than a wide
hedge — does a single trusted, tightly-bounded target narrow the ridge the
way Nair's did for exp77 (just pointed at a different VE value), or does
something else limit identifiability even with a tight target?

**Design.** Identical to exp82 in every respect except the VE target:
- `take`: **0.6 fixed** (unchanged from exp82 — still the realistic-range
  pin from exp81, not reopened here).
- Target age band: **6-23m** (unchanged from exp82 — same
  `symp_rate_6_23m`, cohort model integrated to 26 months).
- **VE_TARGET = 0.355, VE_SIGMA = 0.036** (from the 28.1-42.2% 95% CI:
  `(0.422-0.281)/(2*1.96)`) — replaces exp82's 0.45±0.1148.

**Plan.** Same method as exp61→77→82: one Gaussian VE term added to the
exact natural-history composite likelihood, same 6 seeds, same
`differential_evolution` per seed (subprocess-per-seed, exp58's fd fix).
Expect roughly the same per-seed wall time as exp82 (~25-45 min/seed,
~3+ hours total for 6 seeds) since the only change is the target value —
same `symp_rate_6_23m` cost.

**Success criteria.** Direct three-way comparison against exp74
(unconstrained), exp77 (Nair 6-11m, take=0.74), and exp82 (wide
split-the-difference, take=0.6): does this tighter, single-estimate
target narrow `sus_r2` meaningfully below exp82's 0.644 span (ideally
toward something closer to exp77's 0.346, since the sigma here is
actually tighter than exp77's)? Does it touch `sus_r3` at all? If this
narrows well, it's a stronger candidate ridge to carry into the next
booster/primary-series re-simulation step than exp82's was.
