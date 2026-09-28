# Exp 71 — India: recalibrate with widened `repeat_frac` uncertainty

**Result — this corrects exp70's Sweep A. The `Q25`/IR tension is REAL, not
a search-quality artifact. exp57's original single-seed MLE was already
close to the true optimum.** All 6 seeds (identical to exp58's seeds, full
real IR-by-age + full real survival-curve likelihood, `repeat_frac`
uncertainty widened 3x via `DEFF=9`) converge to essentially the same
optimum, unaided, with no pin of any kind:

| seed | logL | `<6m` | `6-11m` | `12-23m` | `repeat_frac` | `Q25` |
|---|---|---|---|---|---|---|
| 20260817 | -260.48 | 0.341 | 1.832 | 0.537 | 0.058 | 20.0 |
| 1 | -260.43 | 0.375 | 1.870 | 0.558 | 0.065 | 21.0 |
| 2 | -260.48 | 0.353 | 1.770 | 0.511 | 0.077 | 20.0 |
| 3 | -260.48 | 0.360 | 1.757 | 0.560 | 0.085 | 20.0 |
| 4 | -260.45 | 0.362 | 1.837 | 0.534 | 0.060 | 20.0 |
| 5 | -260.47 | 0.397 | 1.714 | 0.538 | 0.055 | 20.0 |

logL varies by only 0.05 across 6 independently-seeded full DE runs (11110-
11383 function evaluations each) — as tight as exp58's original convergence
check, and strong evidence this is the genuine (near-)global optimum, not
six lucky/unlucky draws. Every seed lands at `Q25`≈20-21mo — nowhere near
exp70's discovered "good" region (`Q25`≈14-16mo).

## Root cause: exp70 Sweep A used an incomplete objective

Direct check: evaluating exp70's `Q25`=14 best-fit point (near-perfect IR +
`repeat_frac`) under THIS experiment's full objective (real IR-by-age +
real survival-curve likelihood + widened `repeat_frac`) gives
**logL=-305.57** — a 45-log-unit gap below this experiment's ~-260.45
optimum (a likelihood ratio of roughly e^45). That point isn't a competing
good solution; it's decisively worse once the real information is restored.

The reason: exp70's `Q25` sweep **replaced** the real survival-curve
likelihood (individual first-infection/censoring ages for all 243 Vellore
cohort children) with a penalty pinning only the `Q25` SUMMARY STATISTIC.
That discards almost all the information in the survival curve — matching
one quantile says nothing about whether the rest of the curve's shape
(the other 242 children's ages) matches real data. The optimizer found
parameters that hit the `Q25` target cheaply without needing the rest of
the curve to be realistic, producing an illusory "no tension" result.
**exp70's Sweep B (`repeat_frac` pin) did not have this flaw** — it kept
the full real survival likelihood intact throughout, only replacing the
`repeat_frac` term — so that sweep's finding (real, mechanistically coupled
tension between `repeat_frac` and IR, worsening above ~0.22) is unaffected
and still stands. **exp69 also did not have this flaw** (pinned `<6m` while
keeping every other real term, including the full survival likelihood) —
its finding (no real `<6m`/`6-11m` tension) also still stands.

## Corrected picture across exp69/70/71

- **`<6m` vs. `6-11m`**: no real tension (exp69, unaffected by this bug).
- **`repeat_frac` vs. IR**: real, mechanistically coupled tension, worsens
  above ~0.22 (exp70 Sweep B, unaffected by this bug).
- **`Q25` vs. IR/survival-curve shape**: **real tension, exp57's original
  finding confirmed** (exp70 Sweep A's "no tension" conclusion is WRONG,
  invalidated by this experiment; superseded here).

## What this means for recalibration

Widening `repeat_frac`'s uncertainty alone (`DEFF=9`, ~3x wider SE) did not
noticeably move the unconstrained optimum's `repeat_frac` (0.055-0.085,
barely different from what a tight likelihood would already prefer) — the
real binding constraint keeping `Q25` at ~20mo instead of 15.1mo is the full
survival-curve likelihood itself, not `repeat_frac`. **The original
"Pareto tension" — the model cannot simultaneously fit good IR-by-age AND
the real age-at-first-detection distribution — is confirmed structural**,
consistent with the multi-year record before exp69/70's (partly incorrect)
revision. Recalibrating against exp70's discovered region would have meant
recalibrating against a fit that's actually ~45 log-units worse than what
the data already supports — this experiment heads that off before it
happened.

## Caveats

- `DEFF=9` was chosen somewhat arbitrarily (see exp71 README) — since it
  turned out not to be the binding constraint anyway, its exact value
  doesn't change this experiment's conclusion, but a properly-justified
  `repeat_frac` uncertainty (e.g. from an explicit ascertainment-bias model)
  is still worth doing for its own sake, independent of this result.
- This does not by itself re-litigate exp59's `age_binned`-over-`infnum`
  selection, or exp61's VE-constrained work — those built on exp57-58's
  natural-history fit, which this experiment confirms rather than
  undermines.

## Next

- Update `project_india_vellore_tn_2026_06.md` (memory) to correct exp70's
  overclaim — done, cross-referencing this experiment.
- The genuine open question is still whether the `<6m`/`Q25` structure needs
  a mechanism change (two-strain, age-symptom-order interaction, etc.) to
  resolve — exp71 confirms the tension is real, but doesn't diagnose *why*,
  which is exactly where the multi-year arc (exp31-61) already was before
  exp69/70/71.

## Addendum (per AK): visual diagnostic of the confirmed best fit

![exp71's best-seed fit (logL=-260.43, the confirmed near-global optimum) vs. real MAL-ED India data, including the real Kaplan-Meier survival curve (individual-level ages, not just the Q25 summary). The model tracks the real curve almost exactly through ~12 months, then the real data drops sharply and plateaus while the model keeps declining smoothly](figures/best_fit_vs_data.png)

The IR-by-age fit is close (`<6m` 0.375 vs 0.396, `6-11m` 1.870 vs 1.706,
`12-23m` 0.558 vs 0.609) — this is NOT a model that's obviously broken
everywhere. Plotting the real Kaplan-Meier curve (not just the Q25 point)
localizes the miss precisely: the model matches the real data closely
through ~12 months, then the **real data shows a sharp drop right at 12
months followed by a plateau** (very few new first-detections 12-23mo),
while the **model keeps declining smoothly with no such break**. That
12-month location is exactly where MAL-ED's stool-collection protocol
switches from monthly to quarterly — a real, known discontinuity in
detection power that the model's `det_asymp_of_age_months` function
already encodes (detection probability drops from ~36% to ~12% for
asymptomatic infections at that exact age). This is a strong, visually
precise lead for the detection-model diagnostic proposed as next steps
below, not just IR-by-age fitting closely in general.
