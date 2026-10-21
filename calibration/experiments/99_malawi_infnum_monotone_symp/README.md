# Exp 99 — Malawi: infnum refit with P(symptomatic) non-increasing in infection order

**Question.** Exp98 found every Malawi infnum seed (exp96/97) fit a strongly
non-monotone symptom pattern — P(symp) ≈ 0.05 / 0.9 / 0.05 for orders
1 / 2 / 3+. Because a vaccine dose advances the same order counter, this
makes vaccination raise the symptom probability of a child's first
natural infection ~15-20x: biologically backwards, and it drives infnum's
low <6m symptomatic VE and its wrong-direction post-vaccine age shift.
Per AK (2026-10-21): refit infnum with P(symp) constrained non-increasing
in order (later infections — and breakthrough infections after
vaccination — no more symptomatic than earlier ones). What does the
constraint cost the natural-history fit, does the constrained model
still reach Malawi's VE target, and does it still beat age_binned?

**Plan.**
- Reparameterize infnum's symptom probabilities as ratios, mirroring the
  existing susceptibility convention: `p_symp_order1` ∈ [0,1],
  `p2 = p1 × r2`, `p3+ = p2 × r3`, with `r2, r3` ∈ [0,1]. Monotone by
  construction. All other parameters and bounds unchanged from exp96/97.
- Two variants, 6 seeds each, same seeds as exp96/97:
  - `shape`: exp96's multinomial case-age-shape likelihood only. Compare
    best logL to exp96's unconstrained infnum (−4131.74) and age_binned
    (−4160.72) to measure the constraint's cost and whether infnum still
    wins model selection.
  - `ve`: shape + exp97's VE Gaussian term (Madhi 49.4% ± 12.5%, 10wk-12mo,
    take 0.6 fixed, Rotarix 6/10wk). The ridge for downstream impact work.
- Runs on zebra.

**Success criteria.** If the constrained fit stays close to exp96's
unconstrained optimum (a few log-units), the non-monotone pattern was
weakly identified and the constraint is nearly free. If it costs much
more, the shape data genuinely prefers order-2 > order-1 under this
model structure — itself informative (it would suggest the
order-accumulation mechanism is reproducing the age curve for the wrong
biological reason). Either way: report whether `ve` still reaches 49.4%,
and hand the `ve` ridge to a follow-up rerun of exp98's population-impact
and age-shift analysis.
