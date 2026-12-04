# Exp 172 — Hasso `infnum` refit at the 0.6 pin with a wider search and a tighter VE anchor, all three sites

**Date:** 2026-12-04 (written before any run).

**Question.** In [exp167](../167_malawi_booster_take_headroom/SUMMARY.md), [exp168](../168_malawi_booster_headroom_slow_decline/SUMMARY.md) and [exp170](../170_bgd_india_booster_take_decline_sweeps/SUMMARY.md) the Hasso `infnum` fits are the pessimistic ones at every site (Malawi under-1 VE 0.21 against the ITS band 0.25-0.47; India booster VE 53-58% in 2036 at 0.6 under slow decline; Bangladesh one fit). Is that a property of the `infnum` structure on the hospital curve plus the VE anchor, or of how the fits were searched and anchored?

**What is already known (checked before designing this).**
- Malawi: the ITS anchor was already in the likelihood as a Gaussian term (sigma 0.056) in exp127 and exp165 (which adds Madhi 49.4% on its 3-dose schedule). The `infnum` fit still ends at under-1 VE 0.205 at a shape cost of 1.09 log-lik. The ITS term would gain about 4.3 log-lik at 0.37, so reaching the band must cost more than that in shape. The exp165 `infnum` `madhi3_its` and `age_binned` `madhi3` fits sit at the `base_beta` upper bound (log 3.0), so the search may be bound-limited.
- India and Bangladesh: the Hasso `infnum` fits used by exp135-140/149/167/170 are the **shape-only** exp124 fits (`hasso_shape|infnum`), with no VE anchor. VE-anchored versions exist (exp132 India Tamil Nadu direct VE 0.355 +/- 0.036 with the take free: structures reached it at a fitted take of only 0.34-0.39; exp141 Bangladesh PROVIDE Year 1 0.507 and Year 2 0.244 at take 0.7: not reached by any structure, Year 1 0.24-0.36) but they were never put through the booster forecast.

**Design.** `infnum` only, one seed per cell (seed 1721; the DE start population includes the exp124 shape fit and the earlier anchored fit of the same structure, so seeds are not independent searches), course take **fixed at the 0.6 pin** (as in the booster forecasts; m = 0.43), differential evolution as in the source experiments (Malawi popsize 12 / 80 generations as exp165; India and Bangladesh popsize 25 / 150 generations as exp132/141). Three sites, two variants:
- **wide:** the anchor sigmas as in the source experiment, `base_beta` upper bound raised from 3.0 to 10.
- **tight:** the same wider bound and every VE sigma divided by 3, so the VE term pulls three times harder.
Anchors: Malawi ITS <1 y population VE 0.37 (0.25-0.47) plus Madhi 0.494 (mode `madhi3_its`, exp165); India TN direct VE 0.355 +/- 0.036 (6-23 m, 3 doses 42/70/98 d, exp132); Bangladesh PROVIDE Year 1 0.507 +/- 0.0788 and Year 2 0.244 +/- 0.1574 (2 doses 70/119 d, exp141). Six fits on zebra, run concurrently.

**Outputs.** Per fit: case-age log-lik against the shape-only fit (the cost), the anchor VEs achieved, fitted `base_beta` (at bound or not), maternal duration, per-dose take. Then a follow-up experiment (not this one) puts the new fits through the exp167/170 booster forecast.

**Expectation (stated before running, to be checked).** Malawi: widening the bound alone changes little (the fit sits at the cap in `base_beta` but the cost of the ITS band is a shape cost); the tight fit reaches under-1 VE 0.25 or higher only at a case-age cost of several log-lik. India: with the take fixed at 0.6 the anchored fit lowers VE (exp132 needed take 0.34-0.39 for the anchor) so the booster headroom will not improve; the cost is small. Bangladesh: the PROVIDE Year 1 target stays out of reach at take 0.6 (it was out of reach at 0.7), and Year 2 will overshoot; the tight variant pays a large shape cost. If a site's fit improves its headroom, say so in the follow-up.

**Caveats.** Point fits, one seed per cell; the Madhi anchor is a severe-disease estimate applied to symptomatic outcome (exp165 caveats); the TN anchor is the author's own estimate; PROVIDE anchors are for severity-matched All-RVD; the pin is fixed, not fitted.
