# Exp 80 — India: booster-dose analysis re-verified against the corrected ridge

**Result.** exp68's booster-dose conclusions hold up under exp74's corrected
natural-history ridge — the fix that closed ~60% of the Q25 likelihood gap
(exp74) shifts every VE number by a couple of percentage points but changes
none of exp68's qualitative findings: the booster still recovers a large
share of the impact lost to low primary-series take, coverage is still the
dominant lever, and the 6mo-vs-9mo timing effect is still population-wide
irrelevant but concentrated in the 6-11m bin.

| Scenario (coverage=0.664, primary take=0.5, booster take=0.85) | exp68 (stale ridge) | exp80 (corrected ridge) |
|---|---|---|
| No booster — overall (all ages) | 32.9% | 34.3% |
| No booster — under-2 | 44.2% | 46.3% |
| No booster — 6-23m | 45.6% | 47.8% |
| + booster @ 6mo — overall | 52.4% | 54.3% |
| + booster @ 6mo — under-2 | 65.3% | 67.7% |
| + booster @ 6mo — 6-23m | 68.3% | 70.7% |
| + booster @ 9mo — overall | 52.3% | 54.2% |
| 6-11m bin, booster @ 6mo | 68.4% | 71.0% |
| 6-11m bin, booster @ 9mo | 63.6% | 66.1% |

**Validation check against AK's real-world India VE analysis holds, and gets
slightly tighter.** exp68 found the real-world ~40% 6-23m VE landed almost
exactly on the model's take=0.40 no-booster prediction (36.8%). Under the
corrected ridge, no-booster 6-23m VE across the take sweep is 38.8% (0.40) /
47.8% (0.50) / 56.4% (0.60) — the take=0.40 prediction is now even closer to
the real-world figure. This corroborates exp68's reading that primary-series
take is close to the low end of the swept range, and reconfirms (independent
of exp74's fix) that the model's mechanism produces realistic real-world VE
magnitudes.

![Population-wide VE vs booster take, by timing x coverage](figures/booster_ve_grid.png)

![Incremental population impact from adding the booster, by age bin](figures/booster_incremental_impact.png)

## Observations

1. **The corrected ridge shifts every VE number up by ~1-3 percentage
   points but preserves every ordering and gap exp68 reported.** This is the
   same pattern exp78 found for the (unboostered) population-impact numbers
   under the same ridge correction — the exp74 fix moves the natural-history
   fit but doesn't change downstream policy conclusions that were already
   robust across the 6-seed ridge.
2. **The 6mo-vs-9mo timing gap in the 6-11m bin is essentially unchanged**
   (71.0% vs 66.1%, a 4.9pt gap, vs exp68's 68.4% vs 63.6%, a 4.8pt gap) —
   confirms this is a real mechanistic effect (early booster protects the
   incidence-peak bin's early weeks) rather than an artifact of the stale
   ridge.
3. Byte-for-byte reuse of exp68's mechanism and grid (only the ridge source
   changed) means this experiment does not need its own methods discussion —
   see exp68's SUMMARY for the full mechanism writeup and caveats (the one
   flagged simplifying assumption in exp68's README still applies unchanged).

## Next

This closes the re-verification of exp68 against the corrected ridge,
alongside exp78 (population impact) and exp79 (updated primary-series take)
— all three of exp63/68's downstream analyses have now been re-run against
exp74's fix and hold up. No further action needed on the booster-dose
question unless the primary-series take sweep itself is revised again.
