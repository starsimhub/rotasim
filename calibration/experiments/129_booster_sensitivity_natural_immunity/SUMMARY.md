# Exp 129 — What drives Malawi vaccine VE and booster benefit: natural-infection immunity, take or maternal protection?

**Date:** run 2026-11-10; written 2026-11-10.

**Question.** In exp126 and exp128 the no-booster VE moved by tens of points between fits, while the blind-booster increment moved by only about 9. Is the booster benefit driven mainly by how protective a natural infection is (the vaccine dose acts as a pseudo-infection in this model), or by the take pins and maternal protection?

**Method.** Two views of the same question. (1) Associations across the 28 existing Malawi ridges ([exp114](../114_malawi_model_comparison_wide_beta/SUMMARY.md), [exp124](../124_hasso_hospital_age_by_site/SUMMARY.md), [exp127](../127_malawi_hasso_its_anchor/SUMMARY.md); 12 distinct structure × source combinations), Spearman correlations of fitted parameters with the exp126-grid outputs. (2) One-at-a-time sensitivity (`run.py`): 8 base fits (exp127 anchored Hasso fits seed 211 and exp114 detailed `ve` fits seed 31, four structures each); each of `sus_after_1`, `sus_r2`, `sus_r3`, maternal titer scale (0.5–2×), primary course take (0.4–0.9) and booster take (0.5–0.95) moved over a grid with all else fixed; 232 settings, 555 s locally. Outputs per setting: no-booster <2 y symptomatic VE (coverage 0.89, take 0.6, 6/10 wk), blind 9-month booster increment at primary coverage 0.664 and 0.89, 6–23 m all-infection increment, and the shape logL on the Hasso Malawi curve for natural-history perturbations.

**Result.** The VE level is driven mostly by the primary take; the booster increment by the booster take and by natural-infection immunity together. Over the grids, the median across bases of the range in no-booster VE is 20.9 points for primary take (0.4–0.9) against 6.0 for `sus_after_1`, 8.0 for `sus_r3` and 4.0 for maternal protection. For the booster increment the ranges are 10.7 points for booster take, 12.7 for `sus_r3`, 8.6 for `sus_after_1`, 2.8 for primary take and 0.7 for maternal protection. So natural-infection immunity is a first-order driver of the increment, comparable to the booster take, but not of the VE level. Most of these perturbations leave the case-age fit, so they are upper bounds on the sensitivity the data allow.

![Booster increment and no-booster VE against fitted parameters across 28 existing ridges](figures/ridge_associations.png)

![One-at-a-time sensitivity of no-booster VE (top) and booster increment (bottom) on 8 base fits](figures/oat_sensitivity.png)

## Observations

1. **Primary take sets the VE level.** No-booster VE rises 66.9 points per unit of take (range over the grid 20.9 [20.0, 24.4]; the grid stops at the highest feasible take, 0.7 for most fits, 0.8–0.9 for infnum). The increment falls slightly with take (−8.4 points per unit; range 2.8 [2.1, 6.1]).
2. **Booster take sets the increment, not the level.** Range 10.7 [10.0, 13.5] over 0.5–0.95 (about +23.7 points per unit); no-booster VE is unchanged.
3. **Natural-infection immunity moves the increment.** `sus_after_1` 0.2→1.0: increment range 8.6 [6.4, 16.8], VE-level range 6.0 [2.5, 9.8]. `sus_r3` 0→0.5: 12.7 [0.1, 16.3] and 8.0 [0.0, 14.8]. Lower susceptibility (more protection) gives a larger increment.
4. **Agebinned places natural immunity in infection susceptibility.** Its fits have `sus_r2` = 0; at `sus_r2` = 0.25 the anchored agebinned VE falls from 40.3% to 6.2% and its increment from 24.2 to 2.6 points, with the case-age fit 449 logL worse. That cell dominates the `sus_r2` range (4.9 [0.3, 39.3] for VE, 4.7 [3.7, 23.7] for the increment); `sus_r3` is flat for agebinned because `sus_r2` = 0 already removes later infections. The other structures carry natural protection in symptom probabilities by infection order, with fitted `sus_r2` of 0.16–0.56 across the other fits.
5. **Maternal protection matters little in this test.** Scaling the titer from 0.5× to 2× changes maternal duration by tens of days and VE by 4.0 [1.4, 5.5] and the increment by 0.7 [0.3, 1.5]. Maternal duration also sets the highest feasible take, which this test does not vary.
6. **Associations across ridges agree with the controlled test for `sus_after_1` and disagree for `sus_r3`.** `sus_after_1`: increment ρ = −0.90 across ridges and −10.9 points per unit in the one-at-a-time test. `sus_r3`: ρ = +0.61 across ridges but −20.9 points per unit controlled, because agebinned fits have high `sus_r3` and large increments. Maternal duration ρ = −0.66 for the increment across ridges against about 0 controlled; maternal efficacy has ρ = +0.69 with VE level and was not varied separately. The across-ridge plots should not be read causally.
7. **Most perturbations leave the data.** Of 152 natural-history settings, 53 are within 3 logL of their base on the Hasso Malawi curve (`sus_after_1` 15, `sus_r2` 6, `sus_r3` 14, titer scale 18), mostly the grid points near the base value. Moving one parameter without refitting the others costs up to hundreds of logL (e.g. infnum `sus_after_1` = 0.2: −68; agebinned `sus_r2` = 0.2: −449), so the "compatible only" ranges in `outputs/analysis.txt` are close to zero because they contain only a few settings. They do not show insensitivity.

## Acceptance

Usable for the ranking of drivers: primary take pin → VE level; booster take and natural-infection immunity → booster increment; maternal protection → little. Not usable as an identified sensitivity (the sweeps leave the fit; a refit with the parameter fixed is needed, as exp110 and exp116 did for `symp_r2`) or as a causal reading of the across-ridge correlations. Natural-infection immunity is a driver here partly by construction: in this model a taking dose advances the infection-order counter, so the dose is a pseudo-infection and the booster benefit is bounded by the natural-protection parameters. Conditional on Malawi demography, `m = 0.43`, primary take 0.6 (unless varied), and the exp126 booster conventions.

## Next

- Profile `sus_after_1` and `sus_r3` with the other parameters refitted (as in exp110/116) to get data-compatible ranges for the increment.
- Compare structures within India and Bangladesh as well (the cohort-selected age_binned fits against the hospital-curve infnum fits) with the exp103 per-site grid, to see whether the immunity-model choice changes the increment or only the VE level.
- Find an external anchor for natural-infection protection; the MAL-ED re-analysis found none.

## Artifacts

- `run.py` — sensitivity grid (232 settings); `run_one_seed_uk.py` (exp127 copy, shape logL); `hasso_malawi_case_age.csv`; `analyze.py` — tables and figures.
- `outputs/raw_results.jsonl`, `outputs/oat_results.csv`, `outputs/ridge_associations.csv`, `outputs/analysis.txt` (all numbers quoted), `outputs/run_exp129.log`.
- `figures/ridge_associations.png` — parameters against booster increment (top) and no-booster VE (bottom) across 28 ridges; `figures/oat_sensitivity.png` — one-at-a-time lines per base fit, hollow points are settings with the case-age fit worse by more than 3 logL.
