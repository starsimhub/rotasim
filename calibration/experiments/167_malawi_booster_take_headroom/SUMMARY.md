# Exp 167 — Malawi booster headroom against the 75% VE goal, by primary course take

**Date:** run 2026-12-04 (local, 40 fits, 77 s); written 2026-12-04.

**Question.** The goal is 75% VE (<2 y symptomatic, population level). [Exp140](../140_booster_forecast_rollout_series/SUMMARY.md) (course take 0.7, booster take 0.85, booster coverage = MCV1 0.89, actual WUENIC primary series, declining force of infection, mode B) put Malawi booster VE about 3 points above the goal. The Malawi anchor fits pin the programme course take at 0.6 ([exp127](../127_malawi_hasso_its_anchor/SUMMARY.md), [exp165](../165_malawi_madhi_3dose_refit/SUMMARY.md)), and the aim is to run boosters with the primary take pin that best matches the observed rollout data. How much headroom above 75% remains at takes of 0.6, 0.5 and 0.4, how long after introduction does it hold, and does the pin match the observed primary-series VE?

**Method.** `run.py` is exp140's machinery restricted to Malawi, mode B (the forecast-following mode), with the primary course take as a sweep (0.7, 0.6, 0.5, 0.4). The 10 Malawi fits of exp139/140 are used (4 Hasso+ITS fits: `age_binned` x 2 seeds and `infnum` x 2 seeds; 6 cohort/surveillance `infnum+age` fits: r2 = 0.75 x 3 seeds and r2 = 1.0 x 3 seeds). Booster take 0.85 and coverage 0.89 (MCV1), doses at 42 / 70 d, maternal take factor 0.43, rate -4.29%/yr (per-fit decay constants from exp139), booster in 2035 or 2040, 2022-2050. VE = 1 - incidence ratio to the unvaccinated run, shown while unvaccinated incidence is at least 5% of 2022. Design and decision rule were written in `README.md` before the run. Verification: take 0.7 reproduces exp140's Malawi booster VE (cohort/surveillance fits, 2035 booster: 78% in 2036 and 96% in 2045 in both).

**Result.** **At the 0.6 pin a 2035 booster does not reach 75% in its first year (median 72%, 2 of 10 fits at or above 75%); the median fit first reaches it in 2038-2039 and all 10 fits are above 75% by 2045. A 2040 booster at 0.6 reaches 80% in its first year (8 of 10 fits).** Headroom shrinks quickly with take: at 0.5 the median first year at or above 75% is 2042 (2035 booster), at 0.4 it is 2045-2046. Take 0.7 reaches the goal in the introduction year.

![Malawi under-2 symptomatic VE with a booster from 2035 or 2040 by primary course take, median and range over 10 fits, with the 75% goal](figures/headroom_by_take.png)

Under-2 symptomatic VE with the booster, median over all 10 fits [min-max] (`outputs/headroom_table.csv`, `outputs/headroom_summary.txt`):

| Course take | Booster 2035: 2036 | 2040 | 2045 | Booster 2040: 2041 | 2045 | Median first year >= 75% (2035 / 2040 booster) |
|---|---|---|---|---|---|---|
| 0.7 | 78% [67-94] | 86% | 96% | 90% [75-99] | 96% | 2035 / 2040 |
| **0.6** | **72% [61-85]** | 79% | 90% | **80% [65-96]** | 90% | 2038.5 / 2041 |
| 0.5 | 66% [55-74] | 72% | 83% | 71% [59-91] | 83% | 2042 / 2042.5 |
| 0.4 | 60% [50-66] | 65% | 75% | 64% [54-82] | 75% | 2045.5 / 2045.5 |

## Primary-series check: under-1 VE against the ITS anchor

The 0.6 pin comes from the Malawi ITS anchor: a 37% reduction in <1 y symptomatic disease (95% CI 25-47; Ndeketa et al. 2026, medRxiv preprint) at coverage 0.89. Under-1 population VE in 2022 (first two age groups, weighted by the vaccinated arm's age shares, as in exp127; `outputs/under1_ve_2022.csv`):

| Course take | Median [min-max] | Fits inside 25-47% | Distance of median from 0.37 |
|---|---|---|---|
| 0.7 | 0.427 [0.262-0.521] | 8 / 10 | 0.057 |
| **0.6** | **0.350 [0.208-0.423]** | **8 / 10** | **0.020** |
| 0.5 | 0.281 [0.163-0.337] | 8 / 10 | 0.089 |
| 0.4 | 0.218 [0.123-0.259] | 2 / 10 | 0.152 |

At take 0.6 by fit family: `age_binned` Hasso+ITS 0.42 (above target, inside), cohort `infnum+age` 0.37 (r2 = 0.75) and 0.33 (r2 = 1.0) (on target), `infnum` Hasso+ITS 0.21 (below the lower bound, as in exp127 and exp165). At 0.7 the `age_binned` fits overshoot to 0.52 (above 0.47) while the `infnum` Hasso fits remain low (0.27).

## Observations

1. **Headroom is small at the anchor pin and mostly timing.** A 2035 booster at 0.6 is 3 points under the goal in its first year at the median; a 2040 booster is 5 points over. The later booster does better because more of the assumed transmission decline has happened by then, not because the booster acts differently.
2. **Most of the rise in VE comes from the assumed transmission decline, not from the booster.** At take 0.6 primary-only VE is 44% in 2036, 56% in 2045 and 74% in 2050 with no booster. At a fixed 2022 force of infection 75% is not reached in the steady-state runs ([exp98](../98_malawi_population_impact/SUMMARY.md), [exp164](../164_foi_sweep_take1_ve/SUMMARY.md)). These results say the goal is reachable when transmission keeps falling, and how soon depends on the take pin.
3. **The pin is supported but the ITS band does not select it.** Takes 0.5, 0.6 and 0.7 each have 8 of 10 fits inside the band; 0.6 has the closest median (0.350 against 0.37). The best take differs by fit family: `age_binned` fits are closest at about 0.5, the cohort `infnum+age` fits at 0.6, and the Hasso `infnum` fits cannot reach the band even at 0.7.
4. **Fit structure moves the answer about as much as 10 points of take.** At take 0.6 in 2036 the Hasso fits range 61-85% against 70-73% for the cohort/surveillance fits. The Hasso `infnum` fits (under-1 VE 0.21 at 0.6) are pessimistic relative to the anchor.
5. **Time above the goal is also sensitive.** For a 2035 booster the median number of valid years at or above 75% is 16 (take 0.7), 12 (0.6), 9 (0.5) and 6 (0.4).

## Acceptance

Usable for the question asked: how much headroom the booster has above 75% at Malawi under different primary take pins, conditional on the assumed transmission decline. It does not show that a booster alone closes the gap. Limits: the pin and the fits were both tuned to the same ITS anchor, so matching it is expected, not independent; the under-1 check uses the 2022 state of the forecast model (actual rollout series, force of infection at the fitted value), not the exp127 grid cell (steady state, coverage 0.89, 6 mo layout), and the ITS anchor is a preprint; booster take 0.85 and coverage 0.89 are not varied; maternal-antibody interference is modelled as a reduced take in maternally immune infants (m = 0.43 of the unprotected take, the ROTAHOST top-vs-bottom IgG-quartile seroconversion ratio, exp101; m is fixed, not fitted, and exp164 shows the Malawi ceiling is sensitive to it); late-year VE is not quotable (near-elimination, no importation); VE includes herd effects; ten fits are not independent draws (seeds agree closely within a structure).

## Next

- Vary booster take and coverage (0.85 / 0.89 are conventions) to see whether they recover headroom lost at lower primary take.
- Test sensitivity to the maternal take factor m (0.43 here; exp164 shows the Malawi ceiling depends on it) and rerun the Malawi sweep.
- Repeat the take sweep for Bangladesh and India at their own pins to compare headroom across sites.
- Test the transmission-decline dependence: the same sweep with a slower decline (the exp149 slow and no-decline scenarios) to see how much headroom is left when the decline stalls.

## Artifacts

`README.md` (design and decision rule), `run.py` (fits), `analyze.py` (tables and figure), `outputs/raw_results.jsonl`, `outputs/run_exp167.log`, `outputs/headroom_table.csv`, `outputs/headroom_summary.txt`, `outputs/under1_ve_2022.csv`, `outputs/coverage_rotac_series.csv` and `outputs/forecast_scn_smooth_vx_free_cases.csv` (inputs copied from exp140); `figures/headroom_by_take.png`.
