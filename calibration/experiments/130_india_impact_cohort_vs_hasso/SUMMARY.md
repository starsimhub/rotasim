# Exp 130 — India impact and booster: cohort-selected ridges vs the Hasso India fits

**Date:** run 2026-11-10; written 2026-11-10.

**Question.** India's adopted structure (age_binned, fitted to the Vellore cohort with a Tamil Nadu VE anchor) differs from the structure favoured by the Hasso hospital curve ([exp124](../124_hasso_hospital_age_by_site/SUMMARY.md): infnum within 0.1–0.8 logL of saturated, age terms about 4 below). If the two immunity models predict different impacts, the choice matters for decisions; if not, it does not. How different are the vaccine and booster impacts?

**Method.** The exp126 grid (exp106 population model) with India settings from exp103/106: 3-dose 6/10/14 weeks, births 16 and deaths 7 per 1,000, primary coverage 0.664 and 0.85, MCV1 0.97, booster take 0.85 (single dose at 6 or 9 months; rules blind, series, anydose, primcov), `m = 0.43`, FOI ×1. Ridges: exp102 India fits with the TN and Nair VE anchors (age_binned, 6 seeds each, fitted course take 0.67–0.73 TN and 0.82–0.85 Nair) and the exp124 India fits (infage, agebinned, infnum, mono; 2 seeds each; no VE anchor). Common course takes 0.5 and 0.6 for every ridge, plus each exp102 ridge's own fitted take. 1,302 runs locally (1,128 s; `run.py`).

**Result.** At a common take, the age-term structures agree on the VE level and infnum is about 11 points lower; booster increments differ by up to 14 points across ridges, with the cohort ridges highest. At take 0.6 and primary coverage 0.85, no-booster <2 y symptomatic VE is 36.6% (cohort TN), 41.0% (Nair), 35.1% (Hasso infage), 35.7% (Hasso agebinned), 24.6% (Hasso infnum) and 33.9% (Hasso mono). The 9-month blind-booster increment is +33.7 (TN), +35.2 (Nair), +26.7, +27.6, +28.0 and +21.5 points in the same order. The take pin moves the level more than the structure does.

![No-booster VE, VE against course take, and blind booster increment (6 and 9 months) for the six ridge groups](figures/india_cohort_vs_hasso.png)

## Observations

1. **Level at a common take, cov 0.85 (<2 y symptomatic, median [min, max]):** take 0.5: 28.8 [27.4, 31.0] TN, 32.5 [29.1, 34.8] Nair, 27.9 infage, 28.3 agebinned, 19.4 [17.6, 21.2] infnum, 26.8 mono; take 0.6: 36.6 [34.8, 39.1], 41.0 [36.9, 43.6], 35.1, 35.7, 24.6 [22.6, 26.6], 33.9. Cohort TN and Hasso agebinned differ by 0.9 points at take 0.6.
2. **The take pin outweighs the structure.** The cohort TN ridges give 28.8 / 36.6 / 45.5% (take 0.5 / 0.6 / their fitted 0.67–0.73), about 8–9 points per 0.1 of take. At its own fitted take (0.82–0.85) Nair gives 64.3 [63.0, 66.6]%.
3. **Infnum is lower and poorly determined.** 24.6% at take 0.6 against 33.9–36.6% for the other structures. Its two seeds agree on the case-age fit (logL −1675.35, −1674.59) but not on natural immunity: `sus_after_1` 0.17 / 0.43, `sus_r2` 1.00 / 0.34, `sus_r3` 0.97 / 0.01, maternal duration 35 / 49 d. Its 6–23 m all-infection booster increment is +15.7 [0.9, 30.5] (9 months, take 0.6), against +29.6 to +37.2 for the age-term structures.
4. **Booster increments (blind, take 0.6, primary 0.85, <2 y symptomatic), 6 months / 9 months:** TN +37.5 / +33.7, Nair +38.7 / +35.2, Hasso infage +30.1 / +26.7, agebinned +31.0 / +27.6, infnum +32.9 / +28.0, mono +23.7 / +21.5. The 6-month booster gains 2–5 points more than the 9-month one in every group.
5. **The cohort ridges give 6–7 points more than Hasso agebinned at the same level** (33.7 vs 27.6 at 9 months). The fitted natural-immunity parameters are similar (cohort `sus_after_1` 0.81–0.98, `sus_r2` 0.06–0.21; Hasso agebinned 0.99–1.00 and 0.01); the fitted symptom probabilities by age differ (cohort 0.15–0.19 / 0.67–0.88 / 0.25–0.31 for <6 m / 6–11 m / 12+ m; Hasso 0.50–0.54 / 0.82–0.86 / 0.68–0.72), as does the maternal duration (26–29 d vs 74–75 d). I did not isolate which of these produces the gap.
6. **Rule order is unchanged.** Blind > anydose > primcov > series in every group, timing and take.
7. **Not independent comparisons.** The cohort ridges, the Hasso ridges and the infnum seeds differ in data, VE anchor (TN 0.355 for the cohort ridges; none for Hasso) and search effort, so a gap between a cohort and a Hasso ridge is not a pure structure effect. Hasso agebinned against Hasso infnum is the cleaner structure comparison.

## Acceptance

Usable as evidence that, in India, the age-term structures agree on VE level at a common take (35.1–41.0% at take 0.6) and that the choice among take pins (0.5, 0.6, fitted 0.7) moves the level more than that choice does; infnum gives a lower level but is not identified in India (seeds disagree on `sus_r2`, `sus_r3`). The booster increment is less stable across ridges (21.5–35.2 points) than the level; it is smaller on the Hasso fits. Conditional on 3-dose 6/10/14 wk, `m = 0.43`, the exp106 booster conventions, two seeds for Hasso cells, and no VE anchor on the Hasso fits.

## Next

- Refit the Hasso India curve with the TN (and Nair) VE anchor and rerun this grid, as exp127 and exp128 did for Malawi, to separate the VE-anchor effect from the structure effect.
- Do the same for Bangladesh (age_binned cohort fits against the Hasso Bangladesh fits; infnum seeds there are unconverged).
- Test whether the symptom-probability-by-age difference (observation 5) explains the increment gap, by swapping those parameters between the two fits.
- 6- against 9-month dependence on natural immunity: [exp131](../131_booster_timing_natural_immunity/SUMMARY.md).

## Artifacts

- `run.py` — grid on the 20 ridges (1,302 runs); `analyze.py` — tables and figure.
- `outputs/raw_results.jsonl`, `outputs/ve_results.csv`, `outputs/analysis.txt` (all numbers quoted), `outputs/run_exp130.log`.
- `figures/india_cohort_vs_hasso.png`.
