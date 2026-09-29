# Exp 79 — India: what would an updated (higher-take) primary series deliver?

**Result.** At realistic coverage (66.4%, NFHS-5), pushing primary-series
`take` up to ~90% (no booster, no new mechanism — pure post-processing of
exp78's already-computed corrected-ridge sweep) gets the child-relevant
age bins close to or past the 75% impact threshold on their own:

| take | `6-11m` | `<2y` (pop-weighted) | population-wide |
|---|---|---|---|
| 0.50 | 47.7% [36.2, 54.6] | 46.3% [36.4, 52.8] | 34.3% [30.2, 40.6] |
| 0.60 | 56.6% [44.1, 63.9] | 54.8% [44.0, 61.9] | 40.9% [36.3, 48.1] |
| 0.70 | 64.6% [52.1, 72.1] | 62.6% [51.6, 69.8] | 47.5% [42.3, 55.2] |
| 0.74 | 68.4% [56.0, 75.6] | 66.3% [55.3, 73.4] | 50.7% [45.4, 58.6] |
| 0.80 | 71.8% [59.9, 78.9] | 69.7% [59.1, 76.6] | 53.9% [48.4, 61.8] |
| **0.85** | **75.1%** [63.8, 81.7] | 72.9% [62.8, 79.5] | 57.0% [51.5, 64.8] |
| 0.90 | 78.0% [67.6, 84.2] | 75.9% [66.4, 82.1] | 60.0% [54.5, 67.6] |

![Primary-series-only impact vs take, up to 90%, for the child-relevant bins and population-wide — same "which number you quote matters" pattern as exp63](figures/primary_series_take_update.png)

`6-11m` median impact crosses 75% right around `take=0.85`; `<2y` crosses
it around `take=0.90`. Population-wide impact stays well below 75%
throughout this range (60% at take=0.90) — the same "population-wide
framing is misleadingly pessimistic for child health" pattern exp63
already established, now confirmed on the corrected ridge.

## Conclusion

A higher-take primary series alone — no booster required — would already
deliver strong child-relevant impact at today's coverage, crossing 75% in
the `6-11m` bin around take=0.85 and in the `<2y` aggregate around
take=0.90. This is the natural baseline to compare exp80's booster-added
numbers against.

## Caveats

- Pure post-processing of exp78's raw output — no new simulations, so
  this inherits exp78's own caveats (single coverage/FOI scenario shown
  here; the full grid is in `outputs/by_age_bin_results.csv` if a
  different scenario is needed).
- Ridge spread (shading) is real and substantial (~15-20 points at any
  given take) — the median crossing points above should be read with
  that uncertainty in mind, not as sharp thresholds.

## Next

Directly comparable to exp80 (booster analysis re-run on the same
corrected ridge) — the natural next step is placing both side by side to
show how much extra impact a booster buys beyond what a higher-take
primary series already delivers on its own.
