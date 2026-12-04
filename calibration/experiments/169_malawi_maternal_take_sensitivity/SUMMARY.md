# Exp 169 — Malawi booster headroom: sensitivity to the maternal take factor m

**Date:** run 2026-12-04 (local, 210 fits, 332 s; one rerun after fixing a field-name collision that had overwritten the m tag in the year records); written 2026-12-04.

**Question.** Maternal-antibody interference with the vaccine is modelled (exp101) as a reduced take in maternally immune infants, p_M = m * p_U, with m = 0.43 fixed (ROTAHOST top-vs-bottom IgG-quartile seroconversion ratio; a proxy for take, not protection). [Exp164](../164_foi_sweep_take1_ve/SUMMARY.md) showed the Malawi steady-state VE ceiling depends strongly on m when per-dose take is held at 1. How much do the booster headroom results of [exp167](../167_malawi_booster_take_headroom/SUMMARY.md) and [exp168](../168_malawi_booster_headroom_slow_decline/SUMMARY.md) depend on m when the primary course take is held at the 0.6 pin?

**Method.** Exp167's machinery (Malawi, the same 10 fits, actual ROTAC rollout series, booster take 0.85 and coverage 0.89, booster 2035 or 2040, 2022-2050), course take 0.6, under fast (-4.29%/yr, mode B), slow (-1.45%/yr, mode B) and no burden decline (`run.py`; design, designs and a prediction in `README.md`, written before the run). The fits were calibrated at m = 0.43 and are not refit. **Design A:** per-dose p_U re-solved so the average course take over each fit's own maternal status stays 0.6, m in {0.2, 0.43, 0.7, 1.0}. **Design B:** p_U held at its m = 0.43 value and only p_M = m * p_U changes, m in {0.2, 0.7, 1.0} (the course take then moves with m, as in exp164). Booster maternal take m * 0.85 in both.

**Result.** **With the course take pinned at 0.6 (design A), booster headroom is insensitive to m between 0.43 and 1.0: the 2036 and 2045 VE, and the first year at or above 75%, are the same to within about 1 point. If instead the per-dose take is held and m rises (design B), headroom changes enormously, but then under-1 VE leaves the ITS band, so the sensitivity is mainly a statement about how the pin is applied.** At m = 0.2 a 0.6 course take cannot be reached at all for 8 of the 10 fits.

![Malawi under-2 VE with a 2035 booster by maternal take factor m under fast, slow and no decline, designs A (course take re-pinned) and B (per-dose take fixed)](figures/m_sensitivity.png)

Under-2 VE with a 2035 booster at course take 0.6, median over the feasible fits [min-max] (`outputs/m_sensitivity_table.csv`, `outputs/m_sensitivity_summary.txt`):

| Trajectory | Design, m | Primary-only 2036 | Booster 2036 | Booster 2045 | Fits ever at or above 75% (median first year) |
|---|---|---|---|---|---|
| Fast | A, 0.43 (fitted) | 44% | 72% [61-85] | 90% | 10 / 10 (2038) |
| | A, 0.7 | 42% | 71% [62-85] | 89% | 10 / 10 (2038) |
| | A, 1.0 | 41% | 72% [62-86] | 90% | 10 / 10 (2038) |
| | A, 0.2 | 31% | 62% [61-63] (2 of 10 fits feasible) | 77% | 2 / 2 (2044) |
| | B, 0.2 | 29% | 60% [54-68] | 76% | 10 / 10 (2045) |
| | B, 0.7 | 61% | 84% [69-98] | 99% | 10 / 10 (2035) |
| | B, 1.0 | 79% | 98% [77-100] | 100% | 10 / 10 (2035) |
| Slow | A, 0.43 / 0.7 / 1.0 | 41% / 40% / 39% | 67% / 67% / 68% | 76% / 76% / 76% | 8 / 10 (2043) in all three |
| | B, 0.2 | 27% | 54% [46-63] | 63% | 0 / 10 |
| | B, 0.7 | 58% | 80% [59-82] | 89% | 8 / 10 (2035) |
| | B, 1.0 | 75% | 91% [69-97] | 98% | 10 / 10 (2035) |
| None | A, 0.43 / 0.7 / 1.0 | 37% / 36% / 36% | 54% / 54% / 55% | 53% / 54% / 55% | 0 / 10 |
| | B, 0.2 / 0.7 / 1.0 | 23% / 53% / 70% | 41% / 67% / 81% | 41% / 67% / 81% | 0 / 10; 2 / 10; 8 / 10 |

## Primary-series check: under-1 VE in 2022 against the ITS anchor (37%, CI 25-47)

Fits not refit at each m (`outputs/under1_ve_2022_by_m.csv`):

| Design, m | Median [min-max] | Fits inside 25-47% |
|---|---|---|
| A, 0.43 | 0.350 [0.208-0.423] | 8 / 10 |
| A, 0.7 | 0.338 [0.193-0.412] | 8 / 10 |
| A, 1.0 | 0.332 [0.185-0.406] | 8 / 10 |
| A, 0.2 | 0.239 [0.234-0.245] | 0 / 2 feasible fits |
| B, 0.2 | 0.226 [0.178-0.294] | 2 / 10 |
| B, 0.7 | 0.494 [0.261-0.576] | 2 / 10 |
| B, 1.0 | 0.655 [0.345-0.738] | 2 / 10 |

## Observations

1. **Pinning the course take absorbs m.** In design A, m between 0.43 and 1.0 changes VE by about 1 point at every time, trajectory and fit, and the under-1 check stays at 0.33-0.35 (8 of 10 inside the band). The pin re-solves p_U for each m, so m only changes how the 0.6 is split between maternally immune and non-immune infants, which matters little once the pin fixes the average.
2. **Design B reproduces exp164's strong dependence on m, and it is mostly a take effect.** Raising m with p_U fixed raises the average course take, so primary-only VE rises from 44% (m = 0.43) to 61% (0.7) and 79% (1.0) in 2036, and the 2035 booster is at or above 75% in 2036 in 8 of 10 (m = 0.7) and 10 of 10 fits (m = 1.0) under the fast decline. Even with no decline, m = 1.0 gives 81% and 8 of 10 fits at or above 75%.
3. **The ITS anchor argues against m well above 0.43 at the m = 0.43 per-dose take.** Under design B, under-1 VE is 0.49 (m = 0.7) and 0.66 (m = 1.0) against 0.37 (0.25-0.47), and only 2 of 10 fits are inside the band at any m other than 0.43. Caveat: the fits were calibrated at m = 0.43 and would shift if refit, so this is an anchor mismatch, not a constraint on m.
4. **A 0.6 course take needs m above 0.2 for most fits.** At m = 0.2 the pin is unreachable for the 8 fits with maternal mean duration 87-107 d (`age_binned` and `infnum+age`); only the two Hasso `infnum` fits (69-76 d) are feasible, and they are also the lowest-VE fits, so the m = 0.2 design A curves in the figure are not comparable with the others. The threshold lies between 0.2 and 0.43.
5. **The longest-maternal-duration fits respond most to m in design B.** Booster VE in 2036 (fast) at m = 1.0 against m = 0.43: `infnum+age` (104-107 d) 0.98-0.99 against 0.70-0.73; `age_binned` (87-88 d) 1.00 against 0.84-0.85; Hasso `infnum` (69-76 d) 0.77-0.82 against 0.61-0.62.
6. **Slow-decline counts flip at the threshold.** Under slow decline the median 2045 VE is 76% for m between 0.43 and 1.0, so the number of fits at or above 75% in that single year is 8 / 10 (m = 0.43) and 5 / 10 (0.7 and 1.0); the number that ever reach it is 8 / 10 in all three.
7. **Prediction check.** Written beforehand: design A mildly sensitive (confirmed, in fact negligible between 0.43 and 1.0); design B strongly sensitive (confirmed); long-maternal fits most sensitive (confirmed for `infnum+age`; the `age_binned` fits hit the 100% ceiling).

## Acceptance

Usable for the question asked. The Malawi headroom conclusions of exp167 and exp168 do not depend on m as long as the primary course take is pinned (0.6) and re-distributed across maternal status, which is how the pin has been applied. The remaining dependence is on the pin itself: it is taken from seroconversion trials that already include maternal-antibody interference, and design B shows the results move a lot if the take applied to infants is more favourable than that pin implies. Limits: fits not refit at each m, so VE away from 0.43 is partly an anchor mismatch; m = 0.2 is feasible for only 2 of 10 fits; booster take 0.85 and coverage 0.89 not varied; fitted FOI taken to represent 2022; no importation; VE includes herd effects; Malawi cohort fits follow the slow decline poorly (exp149 observation 5); the 10 fits are not independent draws.

## Next

- Refit the Malawi structures at m = 0.2, 0.7 and 1.0 with the ITS anchor, to see whether the anchor constrains m once the fits can adapt (and what maternal duration the fits then choose).
- Extend the take and decline sweeps to Bangladesh and India at their own pins (planned next).
- Check whether the Malawi seroconversion trials' maternal-immunity mix matches the fitted maternal durations (87-107 d), since the pin assumes it.

## Artifacts

`README.md` (design, prediction), `run.py` (fits), `analyze.py` (tables and figure), `outputs/raw_results.jsonl` (per-fit results), `outputs/run_exp169.log`, `outputs/m_sensitivity_table.csv`, `outputs/m_sensitivity_summary.txt`, `outputs/under1_ve_2022_by_m.csv`, `outputs/coverage_rotac_series.csv` and `outputs/forecast_scn_smooth_vx_free_cases.csv` (inputs copied from exp167); `figures/m_sensitivity.png`.
