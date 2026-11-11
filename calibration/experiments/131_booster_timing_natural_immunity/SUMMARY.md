# Exp 131 — Does the booster's dependence on natural-infection immunity differ between a 6-month and a 9-month booster?

**Date:** run 2026-11-10; written 2026-11-10.

**Question.** [Exp129](../129_booster_sensitivity_natural_immunity/SUMMARY.md) measured the sensitivity of the 9-month booster increment to natural-infection immunity. More infants have had a natural infection by 9 months than by 6, so the booster might depend more on how protective earlier infections are at 9 months. Is that so?

**Method.** Exp129's one-at-a-time grid unchanged (8 base fits: exp127 anchored Hasso fits seed 211, exp114 detailed `ve` fits seed 31; `sus_after_1`, `sus_r2`, `sus_r3`, maternal titer scale, primary take, booster take; 232 settings) with the booster given at 6 and at 9 months, rules blind and series, primary coverage 0.664, MCV1 0.89, booster take 0.85, primary take 0.6 unless varied. 610 s locally (`run.py`). The perturbations leave the case-age fit (exp129 observation 7), so the ranges are upper bounds.

**Result.** The dependence on `sus_after_1` is somewhat stronger at 9 months for the symptomatic increment, and the dependence on `sus_r2` and `sus_r3` is the same at both timings. Blind-booster <2 y symptomatic increment, median over the 8 bases: range over `sus_after_1` 0.2–1.0 is 8.6 points at 9 months against 6.5 at 6 months (slope −10.8 against −8.1 points per unit); over `sus_r3` 0–0.5 it is 12.7 against 12.3; over `sus_r2` 4.7 against 4.4. The 6-month booster gives 2.1–4.1 points more increment than the 9-month one in every base fit at take 0.6.

![Booster increment (top) and 6-month minus 9-month increment (bottom) against susceptibility after 1, 2 and 3 infections and booster take](figures/booster_timing_sensitivity.png)

## Observations

1. **`sus_after_1`, symptomatic <2 y.** Blind: range 6.5 [4.9, 13.3] (6 months) against 8.6 [6.4, 16.8] (9 months); series: 4.2 against 5.7 (slopes −5.3 against −7.2). The 6-month minus 9-month difference shrinks from +3.2 points at `sus_after_1` = 1.0 to +1.0 at 0.2: when a first infection is strongly protective, the two timings converge.
2. **The all-infection increment (6–23 m) does not show it.** `sus_after_1` range 6.6 (6 months) against 6.0 (9 months, blind), and 3.7 against 3.7 (series). So the timing effect appears only in the symptomatic outcome.
3. **`sus_r2` and `sus_r3`: no timing difference.** Symptomatic blind: 4.4 against 4.7 and 12.3 against 12.7; all-infection `sus_r3` 25.5 against 24.1. The 6-month minus 9-month difference is +2.7 to +3.0 across `sus_r2` and +2.7 to +3.7 across `sus_r3`.
4. **Maternal protection matters a little more at 6 months.** Titer scale 0.5–2×: symptomatic range 1.8 against 0.7, all-infection 4.7 against 1.7. Infants at 6 months are more often still maternally protected.
5. **Take parameters.** Booster take range 12.1 (6 months) against 10.7 (9 months); primary take 3.4 against 2.8.
6. **Base fits.** Increment at take 0.6 (blind, 6 / 9 months): Hasso+ITS infage 21.8 / 18.4, agebinned 27.1 / 23.6, infnum 22.7 / 19.7, mono 20.7 / 18.0; detailed infage 20.9 / 18.3, agebinned 22.1 / 19.3, infnum 26.9 / 22.8, mono 19.8 / 17.7.
7. **Mechanism not measured.** I did not compute what share of infants had already been infected at each booster age, so the link to the extra infections by 9 months is an interpretation, not a result.

## Acceptance

Usable as evidence that the booster timing does not change which natural-immunity parameters matter (susceptibility after 1 and 3 infections dominate at both timings) and that the `sus_after_1` dependence of the symptomatic increment is about 30% stronger at 9 months. Not identified: off-fit perturbations of 8 fits, one outcome definition per row. Conditional on Malawi demography, `m = 0.43`, primary coverage 0.664 and the exp126 booster conventions.

## Next

- Profile `sus_after_1` and `sus_r3` with the other parameters refitted, for data-compatible ranges (exp129 Next).
- Report the share of infants with 0, 1, 2+ prior infections at 6 and 9 months in each base fit to test the mechanism.
- Repeat for India and Bangladesh ([exp130](../130_india_impact_cohort_vs_hasso/SUMMARY.md) shows the 6-month booster ahead there too).

## Artifacts

- `run.py` — exp129 grid with 6- and 9-month boosters; `analyze.py` — tables and figure.
- `outputs/raw_results.jsonl`, `outputs/oat_timing_results.csv`, `outputs/analysis.txt` (all numbers quoted), `outputs/run_exp131.log`.
- `figures/booster_timing_sensitivity.png`.
