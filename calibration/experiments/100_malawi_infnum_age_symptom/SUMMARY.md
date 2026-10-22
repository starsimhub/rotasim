# Exp 100 — Malawi: age-modulated symptoms on top of monotone infnum

**Date:** 2026-10-22.

**Question.** [Exp99](../99_malawi_infnum_monotone_symp/SUMMARY.md) showed that
forcing infnum's P(symptomatic) to be non-increasing in infection order costs
~25 log-units of natural-history fit and collapses the VE fit to 5–10% (target
Madhi 49.4% ± 12.5%). Can an explicit age term in the symptom model carry the
Malawi case-age curve instead, so the monotone order effect is cheap and the VE
target is reachable again? Model: `P(symp | order, age) = p_age[bin] × m_order`
(bins <6m / 6–11m / 12m+; `m1 = 1, m2 = r2, m3+ = r2·r3`, `r ∈ [0,1]`); nests
exp99 (equal `p_age`) and exp97 age_binned (`r2 = r3 = 1`) exactly. See
[README](README.md).

**Result.** The age term recovers part of the shape fit but not the VE. Best
shape logL is −4147.89 (exp99 −4157.29; age_binned −4160.72; exp96's
unconstrained infnum −4131.74), and every one of the six VE-constrained fits
misses the target (VE 5.8–17.8%). **The VE miss is not evidence about the
symptom structure.** The fits that miss it (this experiment, exp99, exp97
age_binned) all have long fitted maternal immunity, and the cohort vaccine dose
never acts on maternally-immune infants, so almost no dose has any effect.

![Shape logL, achieved VE, and VE vs fitted maternal duration across Malawi models](figures/maternal_duration_and_ve.png)

## Observations

1. **Shape fit (6 seeds, all rc=0).** logL −4147.89 (seed 2) to −4152.28. That is
   ~8–13 log-units better than age_binned and ~5–9 better than exp99's best, but
   16–20 short of exp96 infnum. Partial rescue by the README's criteria.
2. **Fitted symptom pattern.** `p_age` rises with age in every seed (about
   0.2–0.4 under 6m to 0.5–1.0 at 12m+). Four of six seeds put m2 < 0.01
   (symptoms essentially only from first infections); seeds 2 and 5 keep m2 ≈ 0.9.
3. **VE-constrained fits (6 seeds).** Joint logL −4155.47 to −4160.57; VE
   9.7, 16.6, 9.2, 5.8, 17.8, 10.6% for seeds 20260817, 1, 2, 3, 4, 5. Exp97's
   unconstrained infnum reached 43–50%; age_binned 11–14%.
4. **Code is not the cause.** In both `shape` and `ve` modes the exp100 model
   reproduces exp99 seed 3 (VE 0.054494, joint −4163.4991) and exp97 age_binned
   seed 1 (VE 0.110512, joint −4166.4636) to 10+ digits.
5. **Vaccine mechanism skips maternal stages.** `_apply_vaccine_dose` advances
   only the order blocks, never the maternal (M) stages (documented as a caveat
   in exp67: "dose-transfer excludes maternally-protected children"). For exp100
   seed 4, 94% of infants are still in M at the 42-day dose and 69% at 70 days;
   VE is 17.8% at take 0.6 and only 27.8% even at take 1.0
   (`outputs/maternal_diagnostic.txt`, from `diagnose_maternal_stages.py`).
6. **Where it bites (fitted mean maternal duration; fraction still maternally
   immune at the 42 / 70 d doses):**

   | Fit | Mean duration | At 42 d | At 70 d |
   |---|---|---|---|
   | Bangladesh exp92 | 28–34 d | 12–25% | ≤2% |
   | India exp83 | 26–30 d | 8–15% | ~0% |
   | Malawi infnum exp97 (unconstrained) | 31–34 d | 17–25% | 1–2% |
   | Malawi age_binned exp97 | 83–90 d | 91–93% | 60–67% |
   | Malawi monotone infnum exp99 | 114–117 d | 97–98% | 83–84% |
   | Malawi infnum+age exp100 | 92–114 d | 94–97% | 69–83% |

   (Bangladesh/India use doses at 42/70/98 d; the Bangladesh first-dose
   exclusion is 12–25%, not ~1% as first reported in conversation, which assumed
   the wrong dose ages.) Bangladesh and India are therefore only mildly
   affected; the Malawi fits other than the unconstrained infnum are not.
7. **Long maternal immunity is not itself the problem.** Maternal immunity
   lasting ~6 months is a standard assumption and is consistent with the Malawi
   ROTAHOST data below (maternal IgG reaches its lowest-quartile threshold at
   ~6.2 months, nadir ~8.4 months). The fitted 90–117 d is, if anything, shorter
   than that. The inconsistency is in the vaccine mechanism: it gives **zero**
   response to maternally-immune infants, whereas the trial data show a
   **reduced** one. At 6 months of maternal immunity the mechanism would
   exclude essentially every dose.
8. **Empirical constraint on the response (digitized from PLOS Med
   10.1371/journal.pmed.1004734 Fig 2B/2D; Malawi, Rotarix at 6/10 wk, n = 84;
   data in [`../../malawi_data/`](../../malawi_data/README.md)).** Post-vaccine
   seropositivity (detectable IgA at 14 wk) by maternal IgG quartile: lowest
   14/21 (67%), middle 16/42 (38%), highest 6/21 (29%); OR low vs high 5.0 (paper
   5.8, 95% CI 1.6–24.2). Response is reduced, not abolished: the top quartile
   responds at ~0.43× the rate of the bottom. Fig 2B and 2D give identical
   counts. Caveats: seropositivity is a proxy for take, not protection; overall
   seropositivity is 43%, below the take = 0.6 pinned from other trials; one
   small cohort.
9. **Takeaway on the take pin.** Take 0.6 comes from seroconversion trials of
   infants who mostly had maternal antibody, so it already contains the
   interference; zeroing the dose for maternally-immune infants on top of that
   double-counts it.

## Acceptance

Not usable for VE or impact work. The shape fits (obs. 1–2) are valid, but the
`ve` fits and every conclusion that rests on them are confounded by the vaccine
mechanism. In particular, the claims that age_binned "structurally can't reach"
the VE target (exp97) and that monotone infnum can't either (exp99, this
experiment) are not established; they may largely reflect obs. 5–6. Committed
exp97/exp99 SUMMARYs are left unedited; this is the correction.

## Next

- **Decide the maternal-interaction form before any VE refit** (AK, to read the
  literature first): a reduced-response multiplier on take for maternally-immune
  infants, ideally as a function of maternal titer (obs. 8). Not arbitrary only
  if it is tied to data like obs. 8. Open question whether the multiplier
  reconciles the 43% Malawi seropositivity with the 0.6 take pin.
- Once the mechanism is settled, rerun the Malawi VE diagnostics on the exp97
  (infnum, age_binned), exp99 and exp100 parameter sets to see how much of the
  VE gap closes **before** launching new fits. Then revisit whether infnum's
  order-dependent symptom pattern (exp98) still needs to be constrained.
- Deferred: Pitzer-style separate vaccine-status tracking (structurally unlike
  the other sites).
- Linked ROTAHOST data (MLW request) deliberately not pursued for now.

## Artifacts

- `outputs/seed_runs_shape.jsonl`, `outputs/seed_runs_ve.jsonl` — per-seed best
  parameters, logL, VE, `p_symp_age`, `order_mult`, wall time (from zebra;
  `run_exp100.log` is the orchestrator log).
- `outputs/maternal_diagnostic.txt` — obs. 5–6 numbers
  (`diagnose_maternal_stages.py`).
- `figures/maternal_duration_and_ve.png` — `plot_results.py`; left, shape logL;
  middle, achieved VE vs target band; right, achieved VE vs fitted maternal
  duration.
