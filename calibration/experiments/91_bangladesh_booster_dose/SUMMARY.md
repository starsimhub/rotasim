# Exp 91 — Bangladesh: 4th-dose booster on top of the primary series (both models)

**Result.** The booster adds a large, real increment in Bangladesh —
comparable in magnitude to India's (~22-27 percentage points at the best-case
grid corner) — but starts from and lands on a much lower baseline than
India's, consistent with exp88/90's finding that Bangladesh's population-
impact ceiling is structurally capped. At the single best-case scenario
tested (coverage=0.85, primary take=0.60, booster take=0.95, 6mo timing):

| | no-booster | +booster | increment |
|---|---|---|---|
| age_binned, 6-11m | 43.3% | 69.4% | +26.1pt |
| infnum, 6-11m | 46.4% | **73.0%** | +26.6pt |
| age_binned, population-wide | 35.0% | 57.1% | +22.0pt |
| infnum, population-wide | 37.1% | 60.0% | +22.9pt |

`infnum`'s `6-11m` bin gets within 2 points of the 75% threshold at this
single best-case corner — the closest any scenario in this arc has come —
but doesn't cross it. At realistic coverage (0.664) and more conservative
take values, totals stay well below 75% (see figure).

![Total population-impact VE with/without booster, both models, both timings](figures/booster_total_ve.png)

## Observations

1. **The booster is NOT capped the same way the primary series alone is** —
   it still delivers nearly as large an increment in Bangladesh as it did
   in India (exp81/84/87's ~18-27pt range) — the high-`sus_r3` floor
   caps the ACHIEVABLE TOTAL, not the booster's marginal value specifically.
   Makes sense mechanistically: the booster gives people one more chance
   to advance past wherever they're currently stuck on the SAME leaky
   order chain, regardless of how leaky that chain's endpoint is.
2. **`infnum` consistently outperforms `age_binned`** by ~3-5 points
   across scenarios (same direction as exp66/90's findings) — the two
   models still agree on the qualitative picture (booster helps a lot,
   75% stays out of reach except at the single most favorable corner).
3. Uses India's placeholder primary-take grid (0.40/0.50/0.60) and
   schedule/coverage convention, per README — Bangladesh's own take-pin
   hasn't been established yet (that's the next step).
4. Ran on zebra, both models, full grid (540 booster + 54 no-booster sims
   per model) in under 2 minutes.

## Next

This completes the foundational-model-building phase of recreating
India's arc for Bangladesh (natural history → direct-VE ridge → VE-
constrained fit → population-impact model → booster model, now all in
place, using the corrected exp89 ridge throughout). Per the original
plan: next is establishing Bangladesh's own realistic take pin against
real-world evidence (India's exp79-83 equivalent), then the matched-
settings VE-constrained refits and dose-independence test.
