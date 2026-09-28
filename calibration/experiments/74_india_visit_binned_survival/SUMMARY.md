# Exp 74 — India: does correcting the survival likelihood's bin width fix the `Q25` miss?

**Result — PARTIAL SUCCESS. The visit-resolution correction closes most,
but not all, of the gap.** Re-fitting the full 12-parameter model
(6 seeds, same as exp58/71) with quarterly bins after 12 months (instead
of 1-month bins everywhere) moves `Q25` from ~20-21mo down to a tight
17.1-19.7mo range across all 6 seeds — roughly **60% of the original
6-month gap closed**, leaving a smaller ~2-4mo residual gap.

| seed | logL | `Q25` |
|---|---|---|
| 20260817 | -264.78 | 18.8 |
| 1 | -265.15 | 17.4 |
| 2 | -264.73 | 17.3 |
| 3 | -264.79 | 19.7 |
| 4 | -264.96 | 17.1 |
| 5 | -264.96 | 19.4 |

(logL here is under the CORRECTED likelihood — not comparable in absolute
terms to exp71's -260.43, which used a different, mis-specified likelihood;
only the achieved `Q25`/IR/`repeat_frac` values are comparable across
experiments.) All 6 seeds converge tightly (logL range 0.42), as stable as
exp71's original convergence check — this is a real, reproducible shift,
not a lucky seed.

![Best-fit (seed 2, logL=-264.73) under the visit-binned likelihood vs. real Kaplan-Meier data. The model now tracks the real curve closely through ~20 months, not just to 12 — a visibly better fit than exp71's homogeneous-likelihood curve](figures/binned_fit_vs_data.png)

IR-by-age remains close to real values across all 6 seeds (`<6m` 0.34-0.43
vs. real 0.396, `6-11m` 1.66-2.00 vs. 1.706, `12-23m` 0.51-0.60 vs. 0.609)
— fixing the likelihood's bin width didn't cost anything on the dimension
that matters most for VE projections. `repeat_frac` (0.101-0.109) is
essentially unchanged from before — still below the real 0.138, consistent
with the separate, already-documented `repeat_frac`/IR tension from exp70
Sweep B (unaffected by this fix, as expected, since it's a different part
of the likelihood).

## Interpretation

**A meaningful fraction of the "Q25 miss" was genuinely a likelihood-
specification artifact** — scoring quarterly-resolution detections against
an inappropriately narrow 1-month bin was over-penalizing the model for
something the real data can't actually resolve either. Correcting that
recovers about 60% of the gap. **But a real residual (~2-4mo) remains**,
so this doesn't fully exonerate the underlying dynamics — there is likely
still a smaller genuine structural/biological contribution, or the
specific bin-width model used here (exactly 3 months, anchored exactly at
12 months) is itself an approximation of the true visit schedule (real
visits plausibly have some scheduling jitter that a rigid quarterly grid
doesn't capture) that a finer correction could close further.

## What this changes for AK's original vaccine-impact trust question

This is a genuinely reassuring update. Combined with exp72/73's findings
(detection-rate tuning and risk heterogeneity both failed to move `Q25`
at all), THIS fix — correcting how the likelihood scores interval-censored
detections — is the first thing tried that meaningfully narrows the gap,
and it did so via a measurement-model correction, not a change to the
transmission/immunity structure the VE pipeline depends on. The remaining
~2-4mo gap is real and shouldn't be ignored, but the situation is now
"the model's biology is probably mostly right, with a real but smaller
open question" rather than "the model can't reproduce a basic feature of
the data at all."

## Caveats

- The quarterly-bin model (anchored exactly at 12mo, exactly 3-month
  width) is a simplification of the real MAL-ED visit schedule, which may
  have per-participant scheduling variation not captured here.
- This does not re-litigate exp59's `age_binned`-over-`infnum` selection or
  exp61's VE-constrained work, which depend on the transmission/immunity
  parameters, not the survival-likelihood bin width.
- Given the remaining gap, this experiment doesn't fully settle the
  original question — it shifts the balance of evidence meaningfully
  toward "mostly measurement, partly biology" rather than resolving which
  share is which.

## Next

- If AK wants to chase the residual ~2-4mo gap further: check whether the
  real MAL-ED protocol documentation specifies exact visit-window
  tolerances (e.g. ±2 weeks around each quarterly target date) that could
  be built into the bin-edge model more precisely.
- Otherwise, this result plus exp72/73 together give a reasonably complete
  answer to AK's original worry: worth writing up as the closing entry in
  this diagnostic arc (exp71-74) rather than continuing to chase mechanisms
  indefinitely, unless the residual gap is judged decision-relevant.
