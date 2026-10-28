# Exp 105 — Booster impact at MCV1 (MMR proxy) coverage, Malawi and India

**Date:** 2026-10-28.

**Question.** [Exp103](../103_population_impact_booster_maternal_ridges/SUMMARY.md) set booster coverage equal to
primary-series coverage. The plan (colleague's suggestion, 2026-10-20) is to use measles-containing-vaccine (MCV1/MMR)
coverage as a realistic proxy for late-infancy booster uptake. What do the Malawi and India booster impacts become when booster
coverage is the WUENIC MCV1 value? Bangladesh is excluded (VE anchors still do not fit; exp102).

**Method.** Same population model and ridges as exp103 (exp101 Malawi infnum+age, exp102 India TN/Nair/Chaudhary, `m = 0.43`,
6 seeds each; Malawi course take 0.6, India each seed's fitted take; FOI ×1). Booster coverage = 2024 WUENIC MCV1 from
`2024_WUENIC_MCV_coverage_prepped_for_R_model.csv` (IRV/IPM-Rota folder): Malawi 0.89, India 0.97 (national; no Tamil Nadu value is used).
Booster is a single dose at 6 or 9 months (MCV1 is given at ~9 months), dose-history-blind, booster take 0.75 / 0.85 / 0.95
(a deliberately more immunogenic dose). Primary coverage as in exp103 (Malawi 0.664 and 0.89; India 0.664 and 0.85). 432 serial
runs locally (28 min; `run.py`). Check: at Malawi primary coverage 0.89 the MCV1 value equals the primary coverage, and the result matches
exp103's same-coverage run exactly (55.8% at 9 mo).

**Result.** At MCV1 coverage the booster adds more than in exp103 because MCV1 (0.89 Malawi, 0.97 India) is above the primary
coverage used there. 6-23m all-infection VE, 9-month booster, take 0.85, coverage as stated: Malawi 24% → 50% at primary coverage 0.664
(30% → 56% at 0.89); India TN 41% → 76% (47% → 80% at 0.85); Nair 58% → 87% (65% → 91%); Chaudhary 60% → 87% (68% → 91%). Increments:
Malawi 26–27 points, India TN 32–34, Nair 26–29, Chaudhary 24–28.

![6-23m all-infection VE: no booster, booster at primary coverage, booster at MCV1 coverage](figures/booster_mcv1.png)

## Observations

1. **Malawi.** MCV1 0.89 vs primary coverage 0.664 raises the 9-month booster increment from 20.0 to 26.7 points (6-23m all-infection,
   take 0.85; medians over 6 seeds, range [22.9, 34.1]). At primary coverage 0.89 nothing changes (same booster coverage). Symptomatic <2y VE at
   primary 0.89, 9 mo, take 0.85: 52.5 [33.9, 53.5] → 73.6 [51.2, 77.9]; the upper values are the first-infection-only seeds from exp101, so the
   ~34% → ~51% lower cluster is the cleaner reading.
2. **India.** At MCV1 0.97 the 9-month increment is TN 33.9 / 32.2, Nair 29.0 / 25.7, Chaudhary 27.8 / 24.1 points at primary coverage 0.664 / 0.85
   The TN > Nair > Chaudhary ordering of increments from exp103 holds. The increment is larger at the lower primary coverage, most likely because the
   booster then reaches more children with no primary protection (not tested separately).
3. **Booster take.** Each +0.10 in booster take adds about 3 points to the increment (Malawi 23.6 → 26.7 → 29.7 at 0.75 / 0.85 / 0.95; India TN
   30.5 → 33.9 → 37.3), matching the ~0.3 pts per 0.01 slope of exp103.
4. **Timing.** The 6-month booster increment is 1–2 points above the 9-month one in India (TN 36.3 vs 33.9, Nair 30.7 vs 29.0, Chaudhary 29.5 vs 27.8 at
   primary 0.664) and about 1 point in Malawi (27.5 vs 26.7), the same direction as exp103.
5. **MCV1 coverage above primary coverage is doing much of the work in India.** With primary coverage 0.664 and booster coverage 0.97, the
   dose-history-blind booster vaccinates many children who received no primary dose and gives them a single dose with take 0.85. So the India increments
   here partly measure a new single-dose programme reaching unvaccinated children rather than a top-up of vaccinated ones. The exp86 history-blindness check
   (small effect for India) predates this setting, where booster coverage exceeds primary coverage, and has not been repeated for it.
6. **Symptomatic VE with the booster.** <2y, 9 mo, take 0.85, primary 0.664 / 0.85: India TN 73 / 77%, Nair 85 / 89%, Chaudhary 85 / 90%; Malawi 67%
   (primary 0.664) and 74% (0.89), the Malawi values being the higher first-infection-only cluster median.

## Acceptance

Usable as the MCV1-proxy booster result for Malawi and India under the exp101/102 ridges at `m = 0.43`, conditional on: (a) national 2024 MCV1
(no subnational TN value; India's TN rotavirus coverage assumptions are unchanged); (b) dose-history-blind booster, which matters more here because
MCV1 exceeds primary coverage (obs. 5); (c) the Malawi ridge possibly changing when the `m = 0.70` refits finish; (d) MCV1 standing in for a rotavirus booster
platform, with no adjustment for differences in visit timing or retention. Bangladesh is not updated.

## Next

- Condition booster coverage on primary history (children who missed primary doses are less likely to be boosted) and rerun obs. 5.
- Projected MCV1 coverage 2025–2050 is in the same CSV (Malawi 0.90 in 2025 rising to 0.95 by 2030; India 0.97); use it for a forward-in-time run.
- Rerun on the Malawi `m = 0.70` ridge once the exp101 refits finish.
- Bangladesh once its VE anchor fit is resolved (exp102).

## Artifacts

- `run.py` — runner (loads exp103's `pop_model.py`/`run.py`, reads the WUENIC CSV from OneDrive); `analyze.py` — tables and figure.
- `outputs/raw_results.jsonl` (432 runs), `outputs/ve_results.csv`, `outputs/analysis.txt` (all numbers quoted), `outputs/mcv1_used.json`
  (coverage values and source path), `outputs/run_exp105.log`.
- `figures/booster_mcv1.png` — 6-23m all-infection VE per site and primary coverage: no booster, booster at primary coverage (exp103), booster at MCV1.
