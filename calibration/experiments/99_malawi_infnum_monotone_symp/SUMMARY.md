# Exp 99 — Malawi infnum with P(symptomatic) non-increasing in infection order

**Date:** 2026-10-21.

**Question.** Exp98 found that every Malawi infnum seed from
[exp96](../96_malawi_surveillance_anchor/SUMMARY.md) and
[exp97](../97_malawi_ve_constrained/SUMMARY.md) fit P(symp) ≈ 0.05 / 0.9 / 0.05
for infection orders 1 / 2 / 3+. A vaccine dose advances the same order
counter, so this makes vaccination raise the symptom probability of a
child's first natural infection ~15-20x — biologically backwards. Refit
infnum with P(symp) constrained non-increasing in order (`p2 = p1·r2`,
`p3+ = p2·r3`, `r2, r3 ∈ [0,1]`). What does that cost the natural-history
fit, does the model still reach Malawi's VE target (Madhi 49.4% ± 12.5%),
and does it still beat age_binned?

**Result.** The constraint is expensive and breaks the VE fit. Best shape
logL is −4157.29 vs exp96's unconstrained infnum −4131.74 (**25.5
log-units lost**), and VE-constrained fits reach only **5.4% or 9.8%**
(target 49.4%) — worse than age_binned's 11–14%. The non-monotone
symptom pattern was not weakly identified; under this model structure
the data want order-2 > order-1.

![Shape logL, achieved VE, and fitted P(symp) by order](figures/constraint_cost_and_ve.png)

## Observations

1. **Shape-only cost (6 seeds, all rc=0).** Best logL per seed: −4158.89,
   −4168.65, −4165.32, −4157.29, −4157.29, −4168.65. Seeds 3 and 4 tie at
   the best optimum (−4157.29). Exp96 unconstrained infnum: −4131.74 to
   −4135.33; age_binned: −4160.72 to −4162.54.
2. **Model selection vs age_binned is now marginal.** The best constrained
   infnum beats age_binned's best by 3.4 log-units (−4157.29 vs −4160.72),
   but three of six constrained seeds (1, 2, 5) are *worse* than every
   age_binned seed. infnum's decisive advantage (~29 log-units) is gone.
3. **VE target is missed in every seed.** `ve` mode converges to two
   optima only: seeds 2, 3, 4 → joint logL −4163.50, VE **0.054**; seeds
   20260817, 1, 5 → joint logL −4173.70, VE **0.098**. In exp97 the
   unconstrained infnum hit 0.43–0.50 at no cost. The VE term cost 5–6
   log-units on top of the shape cost, and still did not help.
4. **Fitted symptom pattern.** The constraint is satisfied mostly by
   flattening order 1→2: seeds 2, 3, 4 give P(symp) ≈ (0.17/0.17/0.01),
   (0.41/0.41/0.03), (0.39/0.39/0.02); the −4173.70 optimum puts
   everything on order 1 and zero on orders 2+ (seed 5: 0.99/0/0). The
   data's preference for a low-then-high-then-low profile is being
   approximated by "flat then drop", which loses the age shape.
5. **Interpretation.** Per the README's criterion (cost ≫ a few
   log-units), infnum's order-accumulation mechanism was reproducing the
   Malawi case-age curve through the non-monotone pattern — plausibly for
   the wrong biological reason, as flagged in exp98. That both the shape
   fit and VE degrade under monotonicity suggests infnum's earlier
   "wins" in exp96/97 rested on this pattern.
6. **Caveats.** Seed 5 shape and VE fits both land at the worse optimum
   with a degenerate P(symp) (zeros), and scipy raised
   `invalid value encountered in subtract` warnings in the ODE integration
   during `ve` fits — unlikely to change the picture but not
   investigated. Only a few distinct optima per mode, so DE seed coverage
   of the space is thin. Seed list matches exp96/97 (20260817, 1–5).

## Next

- **Do not hand the `ve` ridge to a rerun of exp98's population-impact
  analysis as infnum's "constrained" answer** — it does not meet the VE
  target. Decision for AK: is Malawi's infnum model of choice still
  defensible given exp98's artifact *and* this cost?
- **Preferred next step (AK, 2026-10-21):** add an age-modulated symptom
  term on top of infnum susceptibility (cf. the age-vs-infnum selection
  at the other sites), so the case-age shape need not be carried by the
  non-monotone order pattern. Keep the monotone-in-order constraint and
  check whether the shape cost and the VE miss both shrink.
- Deferred alternative: decouple vaccine doses from the symptom-order
  counter by tracking vaccination status separately from infection
  history (as Pitzer et al. do), so a dose advances susceptibility order
  only. This would fix the exp98 artifact directly, but it is a
  structurally different model from the other sites in this arc, so it
  is parked until the age-on-infnum route has been tried.

## Artifacts

- `outputs/seed_runs_shape.jsonl`, `outputs/seed_runs_ve.jsonl` — per-seed
  best params, logL, VE, P(symp) by order, wall time (synced from zebra;
  `run_exp99.log` is the orchestrator log).
- `figures/constraint_cost_and_ve.png` — made by `plot_results.py`:
  left, shape logL (exp96 infnum, exp99, exp96 age_binned); middle, VE
  achieved vs target band (exp97 infnum, exp99, exp97 age_binned);
  right, fitted P(symp) by order in `ve` mode.
