# Exp 87 — India: booster/primary-series impact under exp85's Nair-constrained ridge

**Result.** Direct comparison against exp84 (same grid, same `take=0.6`,
only the ridge source differs — exp83's AK-TN-constrained fit vs. this
experiment's exp85 Nair-constrained fit) confirms AK's hypothesis: Nair's
ridge predicts consistently higher VE, both with and without the booster.
But the effect is specifically a **baseline shift**, not an amplified
booster effect — the booster's own incremental contribution is nearly
identical between the two ridges.

At coverage=0.664, booster take=0.85, 6mo timing:

| age bin | no-booster (AK-TN) | no-booster (Nair) | +booster (AK-TN) | +booster (Nair) | increment (AK-TN) | increment (Nair) |
|---|---|---|---|---|---|---|
| 6-11m | 43.9% | 54.1% | 65.1% | 74.5% | 21.2pt | 20.5pt |
| 12-23m | 45.5% | 53.9% | 65.8% | 74.0% | 20.3pt | 20.0pt |
| 24-35m | 45.7% | 52.5% | 65.7% | 72.6% | 19.9pt | 20.1pt |
| 6-23m (pop-weighted) | 44.9% | 54.0% | 65.6% | 74.2% | 20.7pt | 20.2pt |
| ALL (population-wide) | 36.1% | 39.2% | 53.6% | 57.7% | 17.6pt | 18.5pt |

Nair's ridge sits **8-10 percentage points higher** than AK-TN's ridge, in
every child-relevant bin, both before and after the booster. The
booster's own increment is essentially unchanged (~18-21pt either way).
`36m+`/population-wide bins show the smallest ridge gap (3-7pt) — expected,
since `sus_r2` (where the two ridges disagree most; see exp85's SUMMARY)
matters most for the under-3 bins actively cycling through primary-series
and booster doses, not the long-tail `36m+` bin.

## Observations

1. **Mechanistically, this is exactly what exp83/85's `sus_r2` finding
   predicts.** Nair's ridge has lower `sus_r2` (0.27-0.52, i.e. stronger
   incremental protection per dose/infection) than AK-TN's ridge
   (0.69-0.96, weak incremental protection). Since both the primary
   series' later doses AND the booster act through the exact same
   order-advancing mechanism (confirmed in conversation by reading
   `ode_model_age_booster.py` — no separate "booster protection level"
   parameter exists), a ridge with stronger per-step protection raises
   EVERY order-advancing event's payoff roughly proportionally — primary
   dose 2, primary dose 3, and the booster alike. That's why the gap is a
   relatively uniform baseline shift rather than concentrated in the
   booster's increment specifically.
2. **This means "which VE estimate is right" (Nair vs. AK's TN,
   still pending EDGE's view per exp83/85) matters for the ABSOLUTE
   impact numbers EDGE will see, but not for the relative case for the
   booster** (adds ~20pt either way) **or for comparing booster vs.
   improved-primary-series** (both policy levers shift together under
   either ridge).
3. Uses the same grid as exp84 (`take=0.6` only, matching both exp83 and
   exp85's fit assumption; booster take 0.75-0.95; coverage
   0.40/0.664/0.85; both timings).

## Next

Both ridge-dependent impact analyses (exp84: AK-TN; exp87: this one, Nair)
are now done and cross-referenced. The remaining open item is unchanged
from exp83/85: which VE estimate EDGE and AK settle on determines which
of these two tables is the one to report forward.
