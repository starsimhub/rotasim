# Exp 81 — India: revised primary-series-take pin, booster/primary-series comparison, and rollout dynamics

**Result.** exp61/77's Nair-matched `take=0.74` pin doesn't hold up once
weighed against AK's own evidence: a separate TN-design analysis on
overlapping India data found ~40% 6-11m VE (well below Nair's 59%), Patel
et al. (PMC3673012) found India/middle-income seroconversion closer to
~58%, and a population-level VE estimate (accounting for indirect effects)
of ~50% (Ungchusak-style, sciencedirect.com/S0264410X14003405). Evaluating
the *already-fitted* corrected-ridge natural-history parameters (exp74,
no re-fitting) at candidate takes shows **take=0.5-0.6 brackets all three
references** far better than 0.74 does:

| take | direct/TN VE (median [range], 6 seeds) | population-impact `<2y` VE (coverage=0.664) |
|---|---|---|
| 0.50 | 46.1% [24.3, 53.7] | 46.3% [36.4, 52.8] |
| 0.55 | 51.8% [28.7, 60.1] | 50.6% |
| 0.60 | 57.4% [33.5, 66.3] | 54.8% [44.0, 61.9] |
| 0.74 (old pin) | 72.3% [49.1, 82.0] | 66.3% |

(AK's ~40% TN estimate brackets take≈0.50; Nair 59%/Patel 58% bracket
take≈0.60; the ~50% population-level estimate lands almost exactly between
the two.) **Adopted take=0.5 and take=0.6 as the new realistic-range pins**,
replacing 0.74 for all forward projections in this experiment.

With that pin, the booster and an improved primary series both deliver
large, robust gains on top of today's realistic baseline (coverage=0.664,
take=0.5-0.6): primary-series-only impact rises from ~46-55% (`<2y`,
take=0.5-0.6) toward 79-87% as take improves to 0.95; adding a booster
(take=0.85) on top of the 0.5/0.6 baseline adds a further **+13-30
percentage points** of population-impact VE depending on age bin and
coverage (see figures below) — both levers remain worth pursuing.

**Two validated methods findings, not just headline numbers:**
1. **The "always-on" 60-year steady-state shortcut used throughout exp78-81
   is confirmed correct.** A genuine two-phase run (primary series alone to
   its own steady state, then switch on the booster and re-equilibrate)
   matches the always-on approach to within 0.1-0.2 pct points — expected
   for this globally-stable nonlinear age-structured system, now directly
   checked rather than assumed.
2. **But the path there is not monotonic.** After the booster switches on,
   population-impact VE *overshoots* around year 1-2, dips back down, and
   settles to its true steady-state value by ~year 5-10. All reported
   steady-state numbers in this arc are valid (60 years is far past
   settling), but a rollout-trajectory readout in the first few years would
   show a temporarily higher number than the eventual steady state.

![Booster incremental impact, take=0.5](figures/booster_incremental_by_coverage_take050.png)
![Booster incremental impact, take=0.6](figures/booster_incremental_by_coverage_take060.png)
![Primary-series-only impact vs. take (0.5-0.95), by coverage](figures/primary_series_take_by_coverage.png)
![Booster settling curve, single scenario diagnostic](figures/booster_settling_curve.png)
![Booster rollout trajectory, first decade, two EDGE-requested scenarios](figures/booster_rollout_trajectory_first_decade.png)
![Corrected-ridge update of exp61's sus_r2/sus_r3 figure](figures/ve_constrained_ridge_corrected.png)

## Observations

1. **Direct/TN VE and population-impact VE are different quantities, and
   conflating them caused the original confusion this experiment started
   from.** exp61's cohort model has a FIXED, coverage-independent
   `foi_eq` (no herd effect — matches what a test-negative-design study
   measures). The age-structured population model (exp78-81) computes FOI
   endogenously from the simulated population, so vaccinating people lowers
   transmission for everyone (herd effect included). At the same `take`,
   population-impact VE always runs higher than direct/TN VE. This is why
   "take=0.74 matches Nair's 59%" (a direct-VE statement, from exp61's
   cohort model) never implied "population-impact VE at take=0.74 is 59%"
   (it was actually ~68% under the corrected ridge) — two different models
   answering two different questions.
2. **The seed-to-seed VE spread (24-66% at take=0.6) is driven almost
   entirely by `sus_r2`, not `sus_r3`.** Correlation across the 6 seeds:
   `sus_r2` vs. VE = -0.99; `sus_r3` vs. VE = +0.94 but confounded (`sus_r2`
   and `sus_r3` are themselves anti-correlated at -0.96 along the
   unconstrained ridge — `sus_r3`'s apparent correlation is riding on
   `sus_r2`'s real effect, consistent with exp77's finding that the VE
   constraint narrows `sus_r2` but leaves `sus_r3` untouched).
3. **The corrected-ridge update of exp61's Figure** (regenerated from
   exp74 unconstrained + exp77 VE-constrained, since exp61's own
   plot-generation script was never saved to the repo) shows the same
   narrowing direction but a materially different magnitude than the
   original: `sus_r2` span 0.721→0.346 (not the ~6x tightening the old
   figure implied), landing at 0.46-0.81, not the tighter band the old
   red squares showed. `sus_r3` stays wide either way. Superseded the old
   `61_india_ve_constrained_fit/figures/ve_constrained_ridge.png` for any
   forward-facing use.
4. **Operational note, not a science finding:** two background runs this
   session stalled badly (orphaned multiprocessing workers surviving a
   `pkill` on the parent, and separately, a missing `OMP_NUM_THREADS=1`
   guard causing BLAS thread oversubscription) — both are exactly the
   class of bug `ode_model_age_booster.py`'s own top-of-file comment warns
   about. Any new script that imports `ode_model_age_booster` via
   multiprocessing needs the same env-var guard `run_booster.py` uses,
   set before numpy is imported.

## Next

Per AK: this sets up the next phase of the India arc — a genuine joint
refit (natural history + VE likelihood, mirroring exp61→77's method) with
`take` FIXED at 0.5 and 0.6 respectively, against a VE target still to be
decided (candidates: AK's ~40% TN estimate, Patel's ~58%, the ~50%
population-level estimate, or a combined/multi-component likelihood — a
`likelihood-design` question, not a detail to pick arbitrarily). If those
fits are good, re-simulate updated-primary-series and booster impacts
under the jointly-fit ridge. After that, test the importance of the
booster's dose-history-independence assumption (exp68's flagged
simplifying assumption) — a real model extension (adding dose-completion
tracking into the booster mechanism), not just a new sweep. That should
close out a complete arc for India.
