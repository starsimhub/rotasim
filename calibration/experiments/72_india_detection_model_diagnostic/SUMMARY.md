# Exp 72 — India: is the `Q25` miss biology or detection-model misspecification?

**Result — NEGATIVE for the detection-model hypothesis. This is a real
biological/structural mismatch, not ascertainment.** Freeing the 4
detection-model constants (holding the transmission/immunity structure
frozen at exp71's confirmed optimum) barely moves the fit and cannot
reproduce the real data's characteristic shape.

![exp72's best-fit detection curve (blue) is barely different from the hardcoded-detection curve (red dashed) — both decline smoothly through 12-25mo. The real data (gray) shows a sharp drop-and-plateau at 12 months that neither can reproduce](figures/detection_only_fit.png)

| | logL | achieved `Q25` |
|---|---|---|
| Hardcoded detection constants (exp71's frozen values) | -285.67 | ~21mo |
| Best-fit detection (4 params optimized) | -284.41 | 19mo |
| Real data | — | 15.1mo |

Only a 1.3-log-unit improvement from optimizing detection parameters, and
`Q25` only moves 2 months closer (21→19mo), still 4 months short of the
real 15.1mo target. `switch_age_months` (the monthly→quarterly
stool-collection transition, hardcoded at 12 in the real MAL-ED protocol)
was pushed to its upper search bound (15.0) — the optimizer wants to push
it even later than the range tested allowed, which is itself informative:
it's trying to compensate via the ONE detection lever that can shift things
without touching biology, and even at the edge of a generous range, it's
not enough.

## Why detection freedom can't fix this: it's a shape problem, not a level problem

The real Kaplan-Meier curve shows a **sharp drop right at 12 months,
followed by a near-flat plateau through ~23 months** — very few new
first-detections in that window. That's a discontinuous, step-like
feature. A birth-cohort model with **constant force of infection** can only
ever produce a **smooth, continuously-declining** survival curve — no
combination of detection-probability constants can inject a plateau into
an otherwise-monotonic hazard process, because detection parameters only
rescale how much of the underlying (smooth) infection process is observed;
they can't change its shape. This experiment confirms that directly rather
than assuming it.

## What this means for trusting vaccine-impact projections

This is genuinely worth taking seriously, not dismissing. The IR-by-age fit
(which the VE/impact pipeline is built on) still looks good in isolation,
but the fact that the SAME transmission/immunity structure can't reproduce
the real age-at-first-detection curve's shape at all is a real, unresolved
gap in the model's grip on India's actual transmission dynamics — not
merely a matter of tuning constants. Whether that specific gap
(a 12-23mo plateau) also biases the VE/impact numbers isn't established by
this experiment either way; it means the natural-history model has a
demonstrated blind spot, and caution is warranted rather than either full
trust or full rejection of the downstream VE projections built on it.

## Candidate mechanisms for the plateau (not yet tried)

The shape (sharp drop at 12mo, plateau through 23mo, presumably resuming
decline after) suggests something temporarily lowers risk of a first
NEW detected infection specifically in the 12-23mo window, for reasons this
constant-FOI, homogeneous-susceptibility model cannot represent:
1. **Seasonality in transmission** — the current model has no seasonal FOI
   at all. If the real cohort's 12-23mo age window disproportionately
   overlaps a low-transmission season (monsoon/dry-season effects on
   rotavirus transmission are well documented), a fixed seasonal forcing
   term could produce exactly this kind of temporary plateau. Relatively
   cheap to add to the existing ODE (a periodic multiplier on `base_beta`)
   and testable without a full new mechanism.
2. **Heterogeneous susceptibility ("frailty")** — the model currently
   assumes homogeneous risk within an age/order stratum. If some
   fraction of the cohort is persistently higher-risk (gets detected
   early) and the remainder is lower-risk, the population's aggregate
   hazard would show exactly this kind of early-peak/later-plateau
   pattern without needing any change over calendar time.
3. **Two-strain community/wild-type structure** (flagged since exp44,
   never built) — still a live candidate, though this experiment's
   result doesn't specifically point to it over the two options above;
   seasonality and frailty are cheaper to test first given the existing
   ODE machinery.

## Caveats

- Only 4 detection parameters were searched; a genuinely adversarial
  detection-model search (letting each bound go further, e.g.
  `switch_age_months` beyond 15) might close the gap further, but at some
  point the parameter values would stop being defensible against the real
  MAL-ED protocol and shedding/assay literature — this experiment used
  literature-plausible bounds deliberately, not maximally permissive ones.
- The frozen core fit (exp71 seed 1) is one specific point on a
  degenerate/ridge-y surface (`sus_r2`/`sus_r3`, per exp69/70) — a
  different frozen point might interact with detection parameters somewhat
  differently, though the shape argument above (smooth vs. step) should
  hold regardless of which point on that ridge is frozen.

## Next

Per AK: this result argues for testing a real mechanism addition rather
than more detection-model tuning. Seasonality is the cheaper of the two
credible candidates (relatively small ODE change, testable without new
state variables) — worth trying before the bigger structural step
(frailty or two-strain).
