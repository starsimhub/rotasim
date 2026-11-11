# Exp 134 — India: VE and booster increment against force of infection with natural history fixed

**Date:** run and written 2026-11-10.

**Question.** [Exp130](../130_india_impact_cohort_vs_hasso/SUMMARY.md) and [exp126/128](../128_malawi_impact_hasso_its_anchor/SUMMARY.md) showed that structures differ in VE level but less in booster increment, and that across fits the increment tracks the fitted natural-immunity parameters. If every fitted parameter is held at its fitted value and only the force of infection is changed, how do primary-series VE and the booster increment change for infnum and age-binned?

**Method.** Exp130's machinery (3-dose 6/10/14 wk, births 16 / deaths 7, MCV1 0.97, booster take 0.85, m = 0.43) with `base_beta` multiplied by 0.25, 0.4, 0.55, 0.7, 0.85, 1, 1.25, 1.5, 2 and everything else at the fitted values. Ridges: exp124 Hasso India agebinned and infnum (unanchored, seeds 111, 112) and the exp102 cohort TN age_binned fits (6 seeds). Course take 0.5 and 0.6, primary coverage 0.664, blind booster at 6 or 9 months; unvaccinated reference recomputed at each FOI. 1,980 runs locally (`run.py`, 33 min). Outcome: <2 y symptomatic VE.

**Result.** The increment falls with FOI in every structure and the infnum and age-binned curves are nearly parallel. Take 0.6, 9-month blind booster, <2 y symptomatic: age-binned increment 36.0 points at FOI ×0.25, 28.5 at ×1, 20.4 at ×2; infnum (seed 112) 36.8, 30.9, 22.5; cohort TN age_binned 38.2, 34.8, 28.9. The structures differ in the level of VE and in its direction: the no-booster VE falls with FOI in age-binned (38.5 → 31.1 → 26.9%) but is flat to rising in infnum (15.8 → 19.5 → 20.3%).

![<2y symptomatic VE against FOI multiplier: no booster, with a blind 9-month booster, and the increment (9 mo solid, 6 mo dashed), take 0.6 and 0.5](figures/foi_sweep.png)

## Observations

1. **Increment, 9-month blind, take 0.6 (×0.25 / ×1 / ×2):** Hasso age-binned 36.0 / 28.5 / 20.4; Hasso infnum (seed 112) 36.8 / 30.9 / 22.5; cohort TN age_binned (mean of 6) 38.2 / 34.8 / 28.9. Between Hasso infnum and age-binned the gap is 0.8–2.6 points at every FOI. The cohort ridge sits 2–8.5 points above Hasso age-binned across the range (about 5–6 at ×0.55–×1), so the exp130 cohort-vs-Hasso difference persists at every FOI and is not a feature of the FOI value.
2. **The increment is steeper in FOI for the Hasso fits than for the cohort fits.** From ×0.25 to ×2 it drops 15.6 points (age-binned) and 14.3 (infnum), against 9.3 for the cohort mean. The cohort seeds differ by up to 10 points at ×2 (51.3–62.8% blind VE).
3. **No-booster VE moves in opposite directions.** Age-binned and cohort age_binned fall with FOI (38.5 → 26.9; 41.9 → 27.9); Hasso infnum seed 112 rises slightly (15.8 → 20.3). Boosted VE falls in all three, so infnum's increment shrinks with FOI because the boosted VE falls while the unboosted one rises.
4. **6-month against 9-month.** The 6-month increment is larger than the 9-month at every FOI, by 3.4 points for age-binned at ×1 (31.9 vs 28.5) and by 3.8 for cohort (38.6 vs 34.8); the gap widens as FOI rises (age-binned 0.5 at ×0.25, 6.0 at ×2). The infnum 6-month figures (34.5 vs 9-month 30.9 at ×1) are means over both seeds in `analysis.txt`, so they include seed 111.
5. **Take 0.5 gives the same shapes** with levels 5–7 points lower (age-binned no-booster 24.6% at ×1, increment 29.8 at 9 months).
6. **Invalid runs.** The infnum seed 111 solution fails numerically at ×0.25 and ×0.4 (negative incidence in the reference run, 4 reference runs and 3 vaccinated runs dropped) and is near its epidemic threshold at ×0.55 (reference IR 0.09 against 2.5 for seed 112; blind VE 95%). At ×0.7 seed 111 and seed 112 still disagree on the no-booster VE (15.8 vs 19.1). The infnum curves in the figure at low FOI are seed 112 only for ×0.25–0.4 and should be read as such; I have not diagnosed whether the low-FOI collapse is real or a BDF failure.

## Acceptance

Usable as a one-factor sensitivity: with natural history fixed, the booster increment varies by 14–16 points across a 8-fold FOI range in the Hasso fits, which is larger than the 1–8-point spread across structures at any one FOI (observation 1). FOI uncertainty therefore matters more than structure for the increment; structure matters more for the level of VE (infnum about 12 points lower at ×1). The infnum curve below ×0.7 rests on one seed and a solver failure in the other. FOI here is a multiplier on fitted transmission with the same fitted susceptibility, so the age distribution of infection changes with it (the model is not re-fitted to the case-age data at each FOI); the results say how the prediction responds, not that the data support those FOI values.

## Next

- Diagnose the infnum seed 111 failure at low FOI (tighter ODE tolerances, or a different solver) before using it.
- Repeat on the exp132 TN-anchored Hasso fits ([exp133](../133_india_impact_hasso_tn_anchor/)).
- Repeat for Malawi and Bangladesh.

## Artifacts

- `run.py` (exp130 machinery with the FOI grid; `launch`: `WORKERS=10 python3 run.py`), `analyze.py`.
- `outputs/raw_results.jsonl` (1,980 runs), `outputs/foi_sweep_ve.csv`, `outputs/analysis.txt`, `outputs/run_exp134.log`.
- `figures/foi_sweep.png` — rows: course take 0.6 and 0.5; columns: no-booster VE, blind 9-month booster VE, booster increment; one line per seed, colour = ridge. Left and middle columns share a y axis in each row, so the booster's effect is the vertical gap; the right column is that gap in points. Infnum seed 111 is omitted below FOI ×0.85 in the figure only (the tables in `analysis.txt` keep it except for dropped negative-incidence runs).
