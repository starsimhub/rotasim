# Exp 97 — Malawi: VE-constrained joint refit to narrow sus_r2/sus_r3

**Question.** exp96's Step A fit (shape-only, no birth-cohort data) left
`sus_r2`/`sus_r3` essentially unidentified for both models — expected,
since Malawi has no repeat_frac or survival-curve target to help pin
them down, unlike Bangladesh/India. exp96's Step B found `infnum`'s
ridge reaches Madhi et al.'s Malawi infant VE (49.4%, cross-validated by
the Pitzer-group real-world estimate of 50.1% in infants from PMC11576906
— two independent study designs converging on the same number) at
take≈0.67, while `age_binned`'s ridge cannot reach it even at take=0.95.
Per AK: does adding this VE target as a joint constraint (mirroring
Bangladesh's exp67/92 and India's exp61/77/82/83) narrow `sus_r2`/
`sus_r3`, the same way it did for those sites?

**Design.**
- `TAKE=0.6` fixed — no independent Malawi seroconversion estimate
  exists yet, so this borrows Bangladesh's own Rotarix-seroconversion-
  justified value (same vaccine, same LMIC-Africa/South-Asia class of
  setting) as the most defensible available anchor pending anything
  more specific.
- VE target: Madhi et al. 2010 NEJM, Malawi-specific per-protocol
  severe-RVGE efficacy, `VE_TARGET=0.494`, `VE_SIGMA=0.125` (from the
  95% CI 19.2-68.3%: `(0.683-0.192)/(2*1.96)`), window = 10wk (post
  dose-2) to 12mo, matching exp96 Step B's own window convention.
- Joint composite likelihood = exp96's Step-A multinomial shape term +
  a Gaussian VE term, optimized together (not a post-hoc reweighting —
  same method that worked for Bangladesh/India, unlike the reweighting
  approach that failed for both).
- Both models (age_binned, infnum), same 6 seeds, `differential_evolution`
  per seed, Rotarix 2-dose schedule at 6/10wk (42/70 days).
- Runs on zebra.

**Success criteria.** Does `sus_r2`/`sus_r3`'s range narrow relative to
exp96's unconstrained Step-A ridge? Given `age_binned` couldn't reach the
VE target even at take=0.95 in the simple take-sweep (Step B), can a
JOINT refit (letting all natural-history params adjust, not just take)
reach it where the sweep couldn't — or does `age_binned` fail even with
this extra freedom, which would be a stronger structural finding?
