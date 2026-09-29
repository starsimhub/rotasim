# Exp 77 — India: does exp61's VE-constrained `sus_r2` narrowing survive the likelihood correction?

**Result — PARTIALLY CONFIRMED: the narrowing is real but weaker than
originally found.** Under the corrected (visit-binned) likelihood,
`sus_r2` narrows from exp74's unconstrained span of 0.721 to 0.346 when
the direct-VE term is added — a real ~2.1x tightening, but well short of
exp61's original ~6.3x (0.736→0.117 under the old, mis-specified
likelihood).

| | `sus_r2` range | span |
|---|---|---|
| Unconstrained (exp74, corrected likelihood) | 0.033–0.754 | 0.721 |
| VE-constrained (exp61, old likelihood) | 0.401–0.518 | 0.117 |
| **VE-constrained (exp77, corrected likelihood)** | **0.460–0.806** | **0.346** |

`sus_r3` remains wide (0.030–0.417) regardless of the VE constraint —
consistent with exp61's original finding that the vaccine mechanism
(acting through the order-1→2 transition) doesn't touch `sus_r3`
(order-2→3+). `VE` itself lands tightly at the target across all 6 seeds
(0.561–0.587 vs. target 0.59) with essentially no cost to the
natural-history component (`nh_component` -264.69 to -265.01, matching
exp74's unconstrained optimum range of -264.73 to -265.15) — this part of
exp61's finding ("no sacrifice") holds up fully.

## Interpretation

The direction of exp61's finding is right — VE data genuinely does help
constrain `sus_r2` beyond what the natural-history data alone provides —
but the earlier ~6x figure was computed under the likelihood bug exp74
fixed, and shouldn't be quoted going forward. **~2x is the correct
magnitude under the current model.** This is still a meaningful narrowing
(the unconstrained ridge really does span nearly the full parameter range,
0.03-0.75, while the VE-constrained range is a much smaller sub-region,
0.46-0.81), but it's not as tight as previously reported, and confidence
statements about early-life VE/impact predictions should be calibrated to
this weaker number.

## What this means for AK's "is this good enough" question

This refines, rather than undermines, the answer from the last several
turns: early-life (`<18-24mo`) VE predictions remain the best-grounded part
of this model — IR-by-age fits well, the vaccine mechanism is validated
against real VE data, and the VE constraint does narrow the most
decision-relevant parameter (`sus_r2`) meaningfully below the unconstrained
ridge. But the residual `sus_r2` uncertainty (0.46-0.81, not 0.40-0.52) is
real and should be carried forward into any VE/impact range reporting,
not treated as resolved.

## Caveats

- Single seed per grid point per the standing convention throughout this
  arc — 6 seeds is enough to see the range is real and not single-seed
  noise (all exp61-style narrowing patterns replicate qualitatively), but
  exact endpoint values could shift slightly with more seeds.
- This reuses exp61's VE mechanism (Rotavac 3-dose, take=0.74 fixed,
  Nair et al. 6-11m target) unchanged — this experiment only tests
  whether the natural-history side's likelihood correction changes the
  narrowing result, not whether the VE mechanism itself should be
  revisited.

## Next

Any downstream VE/impact reporting for India that cites exp61's `sus_r2`
narrowing should be updated to cite this experiment's range (0.46-0.81)
instead. No further action needed on this specific question unless AK
wants the full VE-ridge/population-impact pipeline (exp60/62/63)
re-run end-to-end against the corrected natural-history model — a larger
undertaking than this targeted check, and only worth it if the ~2x vs.
~6x distinction is decision-relevant for a specific upcoming use of the
India VE numbers.
