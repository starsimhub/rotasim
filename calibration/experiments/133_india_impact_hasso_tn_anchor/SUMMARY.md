# Exp 133 — India population impact and booster on the TN-anchored Hasso fits

**Date:** run and written 2026-11-10.

**Question.** [Exp130](../130_india_impact_cohort_vs_hasso/SUMMARY.md) compared the exp102 cohort ridges with unanchored Hasso India fits and could not separate the effect of the VE anchor from the data source. [Exp132](../132_india_hasso_tn_anchor/SUMMARY.md) refitted the Hasso curve with the same TN anchor. With both the anchor and the take treatment matched, do the cohort and Hasso fits give the same population VE and booster increment?

**Method.** Exp130's grid (3-dose 6/10/14 wk, births 16 / deaths 7, MCV1 0.97, booster take 0.85, m = 0.43, primary coverage 0.664 and 0.85, takes 0.5, 0.6 and each ridge's own fitted take) on the 8 exp132 fits (group `hasso_tn|`), combined with exp130's cohort and unanchored Hasso runs (`analyze.py`). 592 new runs locally (531 s).

**Result.** At a common take the TN-anchored Hasso age-term fits and the cohort fits agree on the level of VE (take 0.6, coverage 0.85, <2 y symptomatic: cohort 36.6%, Hasso agebinned 36.0, infage 35.0, mono 35.6; infnum 20.9), but at each fit's own fitted take they diverge sharply: the cohort ridges (take 0.67–0.73) give 45.5%, the Hasso fits (take 0.34–0.39) give 12–19%. The blind 9-month booster adds +33.7 points on the cohort ridges and 24–28 on the Hasso fits.

![India: no-booster VE and booster increment, cohort ridges against unanchored and TN-anchored Hasso fits](figures/india_tn_anchor_impact.png)

## Observations

1. **Common take 0.6, coverage 0.85, no booster (median [min, max]):** cohort 36.6 [34.8, 39.1]; Hasso unanchored infage 35.1, agebinned 35.7, mono 33.9, infnum 24.6; Hasso TN-anchored infage 35.0, agebinned 36.0, mono 35.6, infnum 20.9. Take 0.5: cohort 28.8; anchored infage 27.8, agebinned 28.6, mono 28.1, infnum 16.2.
2. **Anchoring changes the Hasso VE level little at a common take** (agebinned 35.7 → 36.0, infage 35.1 → 35.0, mono 33.9 → 35.6, infnum 24.6 → 20.9) because the unanchored fits were already close to the anchor at take 0.6.
3. **At the fitted take the answers split.** Cohort age_binned at take 0.67–0.73: 45.5 [45.2, 47.6] (n = 5; the sixth seed's take is off the grid). Hasso TN-anchored at take 0.34–0.35: infage 18.0, agebinned 18.5; infnum (0.39) 11.9; mono (0.36) 19.0. The same VE anchor therefore implies a population VE about 27 points lower for the Hasso fits, entirely through the take.
4. **Blind 9-month booster increment, <2 y symptomatic, primary 0.85, take 0.6:** cohort +33.7 [33.1, 34.7]; Hasso anchored infage +26.7, agebinned +27.5, infnum +28.1, mono +24.2; unanchored infage +26.7, agebinned +27.6, infnum +28.0, mono +21.5. The 6-month increments are 3–4 points larger (cohort +37.5, anchored agebinned +30.9). Anchoring leaves the Hasso increments essentially unchanged (within 0.2 for infage, agebinned and infnum; mono +2.7).
5. **The cohort-versus-Hasso increment gap persists after matching anchor and data treatment:** 6 points (cohort 33.7 against anchored agebinned 27.5 and infage 26.7, 9-month). Not isolated; the exp134 FOI sweep shows the gap holds across FOI, so the transmission level does not explain it (I have not isolated what does).
6. **Rule order is the same everywhere:** blind > anydose > primcov > series > none (9-month, primary 0.664).

## Acceptance

Usable as evidence that (a) with a common take the data source (cohort or hospital curve) changes the VE level little for age-term structures, (b) the booster increment is about 6 points lower in the Hasso fits than in the cohort ridges, and (c) the headline difference in India is the fitted take (0.35 against 0.7), which is not constrained by anything in these experiments beyond the TN anchor. Not usable to choose between take values: both are consistent with the same VE anchor. Conditional on `m = 0.43`, the TN anchor applying to the 3-dose series, and 2 Hasso seeds per structure.

## Next

- Settle the take: a take from an independent source (seroconversion or the Nair anchor) would fix this; the exp134/135 sweeps use 0.7–0.8 for now.
- Understand why the same anchor needs half the take in the Hasso fits (fix the take at 0.7 and refit).
- Bangladesh equivalent.

## Artifacts

- `run.py` (exp130 grid on the exp132 ridges), `analyze.py`.
- `outputs/raw_results.jsonl` (592 runs), `outputs/ve_results_all.csv`, `outputs/analysis.txt` (all numbers quoted), `outputs/run_exp133.log`.
- `figures/india_tn_anchor_impact.png` — comparison of cohort_tn, Hasso unanchored and TN-anchored fits.
