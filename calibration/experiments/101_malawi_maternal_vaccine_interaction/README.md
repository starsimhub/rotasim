# Exp 101 — Malawi: dose advances the counter in maternally-immune infants, with a reduced take

**Question.** [Exp100](../100_malawi_infnum_age_symptom/SUMMARY.md) found that
the cohort vaccine dose never acts on maternally-immune infants (the maternal
stages are untouched), so fits with long maternal immunity (exp97 age_binned,
exp99, exp100: 83–117 d mean, 91–98% still maternally immune at the 6-wk dose)
get almost no vaccine effect. That contradicts the Malawi ROTAHOST data
(PLOS Med pmed.1004734, digitized in `../../malawi_data/`): response is
*reduced, not abolished* by maternal IgG. Per AK (2026-10-22): let a dose
advance the infection-order counter in maternally-immune infants too (as in her
earlier model, where they moved to the vaccinated group), with a reduced take.
Does that make Malawi's VE target (Madhi 49.4% ± 12.5%, 10wk–12mo) reachable for
the fits that missed it, and how much does it depend on the new parameter?

**Design (Malawi cohort model only; other sites updated afterward).**
- *Mechanism.* Parallel maternal tracks: a dose moves a fraction of the
  maternally-immune mass into "vaccinated-while-maternal" stages (6 Erlang stages
  per track, same rate as M) that, on waning, enter order block 1 (after one
  taking dose) or order block 2 (after two) instead of order 0. Unprotected
  infants advance as before. 
- *Take.* Per-infant dose-take probability is `p_U` for unprotected and
  `p_M = m · p_U` for maternally-immune infants. The pinned take of **0.6 is
  interpreted as seroconversion after the full 2-dose course** (AK), not per
  dose: `p_U` is solved so that the average course seroconversion
  `T = 1 − E[(1−p(dose1))(1−p(dose2))] = 0.6`, where the expectation is over
  maternal status at 42 d and 70 d (an infant maternally immune at dose 1 may be
  unprotected by dose 2), using each fit's own maternal duration. `p_U ≤ 1`
  bounds how small `m` can be; infeasible `(fit, m)` pairs are reported, not
  silently clipped. A taking second dose advances the counter again (existing
  mechanism, unchanged).
- *Note on prior sites.* The earlier code applied `take` **per dose**
  (course take = 1 − (1 − take)^n_doses, i.e., ~0.84 for two doses at 0.6;
  ~0.94 for India's three doses at 0.6; ~0.98 for Bangladesh's three at 0.74).
  Reinterpreting the pin as per-course will change those sites too; not done here.

**Plan.**
1. Implement the model change in `cohort_model_infnum_age_maternal.py` (extends
   exp100's model; non-monotone exp97 infnum is expressible via `order_mult`
   values > 1). Verify it reduces to exp100/legacy exactly when `m = 0` and
   `p_U` is set to the legacy per-dose 0.6, and that the unvaccinated path is unchanged.
2. **Diagnostic (no refit, runs locally; light):** for each existing Malawi
   parameter set (exp97 infnum + age_binned, exp99 `ve`, exp100 `ve`; 6 seeds each),
   compute achieved VE on a grid of `m` ∈ {0, 0.25, 0.43, 0.6, 0.8, 1.0}, with
   `p_U` solved for course take 0.6. Report feasibility, `p_U`, and VE. (`m = 0.43`
   is the top-vs-bottom IgG-quartile response ratio from ROTAHOST; not the same
   comparison as maternal-vs-unprotected, but the nearest empirical anchor.)
3. Decide from step 2 whether to refit, and how: (a) fix `m` on a grid with
   maternal duration free (current setup), or (b) tie maternal duration to the
   ROTAHOST IgG decay (threshold at ~6.2 mo; nadir ~8.4 mo) and fit `m`. `m` and
   duration are confounded (both lower VE), so (b) is only worthwhile if
   duration can be externally anchored.

**Success criteria.** If, for fits that missed VE under the old mechanism, the
target becomes reachable at an empirically plausible `m` (feasible and not
pinned at a bound), the exp97/99/100 VE misses were largely the mechanism, and
the Malawi model-selection question (infnum vs age_binned vs monotone) can be
re-opened on a fair footing. If VE stays low even at `m = 1`, the mechanism was
not the main cause and the symptom structure needs another look.
