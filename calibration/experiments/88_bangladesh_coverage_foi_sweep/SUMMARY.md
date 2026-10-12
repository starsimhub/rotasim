# Exp 88 — Bangladesh: population impact vs take, across coverage and FOI scenarios (both models)

**Result.** Bangladesh's population-impact ceiling is structurally much
harder to reach than India's (exp63) under the same vaccine schedule and
coverage assumptions. The 75% population-impact-VE threshold is essentially
**unreachable even at take=0.98** across nearly every (coverage, FOI)
combination, for both models — only 1 of 6 ridge draws crosses it, and
only under the single most favorable scenario tested (FOI×0.7 reduced
transmission, coverage=0.85 high):

| | FOI×1.0 | FOI×0.85 | FOI×0.7 |
|---|---|---|---|
| coverage=0.40 | 0/6 reach 75% | 0/6 | 0/6 |
| coverage=0.664 | 0/6 | 0/6 | 0/6 |
| coverage=0.85 | 0/6 | 0/6 | **1/6** (age_binned: take≈0.93; infnum: take≈0.96) |

(counts identical for both `age_binned` and `infnum`; the table shows
how many of the 6 ridge draws reach 75% at ANY take up to 0.98.)

![Population-wide VE vs take, by coverage x FOI, both models](figures/ve_grid_coverage_foi.png)

This contrasts sharply with India's exp63, where realistic coverage
(0.664) reached 75% at achievable take values for most ridge draws. The
same mechanism, same vaccine schedule/coverage assumptions, and a directly
comparable grid — the difference is entirely in the underlying
natural-history ridge (`sus_r3` in particular, per exp62/63's own finding
that population impact is driven by this parameter).

## Observations

1. **`infnum` tracks slightly above `age_binned` at most points** (visible
   in the figure as dashed-above-solid), consistent with exp66's direct-VE
   finding (`infnum`'s VE ~1.3x higher at matched take) — but the gap
   narrows at population level, and one ridge draw in each model sits well
   below the rest (a wide-ridge outlier, same `sus_r3` non-identifiability
   pattern exp64/65 already found).
2. **Both models give the same qualitative answer** — this isn't a
   model-selection artifact. Bangladesh's natural-history fit (whichever
   structure) implies a population-impact profile that's harder to hit
   75% on than India's, under matched vaccine assumptions.
3. **Caveat, flagged explicitly**: this uses India's borrowed vaccine
   schedule (Rotavac 3-dose 6/10/14wk) and coverage levels (0.40/0.664/0.85),
   since Bangladesh has no real-world post-introduction coverage data yet
   (per AK's standing instruction for this arc). If Bangladesh's actual
   future rollout differs, this ceiling could shift.
4. **Operational notes, not science findings, but worth recording:**
   (a) the first deploy attempt to zebra crashed immediately —
   multiprocessing workers couldn't pickle nested nested nested wrapper
   functions (`run_one_model.<locals>._wrap_unvax`); (b) the first fix
   attempt (module-level globals reassigned before each model's `Pool`)
   also silently failed under THIS environment's `spawn` multiprocessing
   start method (confirmed via a real local end-to-end test, not just an
   inline function call) — spawned workers re-import the module fresh and
   never see a parent's post-import global mutation. Fixed by passing each
   seed's params dict directly through the task tuple instead of relying on
   any global/closure state. Both bugs were caught by actually running the
   real multiprocessing path locally before trusting a remote deploy, not
   by testing the inner simulation function alone.

## Next

This establishes Bangladesh's population-impact baseline (parity with
India's exp63). Per the planned arc: Bangladesh booster model
(India's exp68 equivalent) is the next foundational piece needed before
repeating the take-pin-revision/VE-refit/dose-independence arc.
