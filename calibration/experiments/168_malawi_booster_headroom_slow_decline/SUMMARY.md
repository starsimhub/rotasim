# Exp 168 — Malawi booster headroom against the 75% VE goal when the burden decline is slow or absent

**Date:** run 2026-12-04 (local, 80 fits, about 74 s per scenario); written 2026-12-04.

**Question.** [Exp167](../167_malawi_booster_take_headroom/SUMMARY.md) found that at the 0.6 primary-take pin a 2035 booster reaches 75% under-2 VE about 3-4 years after introduction, and that most of the rise in VE comes from the assumed transmission decline (-4.29%/yr), not from the booster. [Exp149](../149_booster_forecast_slow_and_no_decline/SUMMARY.md) ran slow and no decline at take 0.7. If the decline is slow or stalls, does a booster reach 75% at Malawi at the 0.6 pin, and how much primary take is needed?

**Method.** Exp149's machinery restricted to Malawi, crossed with exp167's take sweep (`run.py`, `analyze.py`; design and a prediction written in `README.md` before the run). The same 10 Malawi fits (4 Hasso+ITS: `age_binned` x 2 seeds, `infnum` x 2 seeds; 6 cohort/surveillance `infnum+age`: r2 = 0.75 x 3 seeds, r2 = 1.0 x 3 seeds); actual WUENIC ROTAC primary series; FOI held at the fitted value until 2022; blind 9-month booster (take 0.85, coverage 0.89 = MCV1) from 2035 or 2040; 2022-2050. **Slow:** -1.45%/yr, mode B, per-fit decay constants reused from exp149. **No decline:** transmission constant. Primary course take 0.7, 0.6, 0.5, 0.4. The fast scenario in the comparison is exp167's output, not rerun. VE = 1 - incidence ratio to the unvaccinated run (masked where unvaccinated incidence is below 5% of 2022).

**Result.** **At the 0.6 pin, a 2035 booster reaches 75% under-2 VE in 8 of 10 fits under slow decline (median first year 2043, against 2038-2039 under the fast decline) and in none under no decline (median 54%, highest single fit 64%). Without a decline no take in the swept range reaches the goal; with a slow decline it takes a take of about 0.6 or higher.**

![Malawi under-2 symptomatic VE with a booster from 2035 or 2040 by primary course take under fast, slow and no burden decline, with the 75% goal](figures/headroom_by_scenario.png)

Under-2 VE with a 2035 booster, median over the 10 fits [min-max] (`outputs/headroom_slow_none_table.csv`, `outputs/headroom_slow_none_summary.txt`):

| Burden decline | Course take | 2036 | 2045 | Fits at or above 75% in 2045 | Fits ever at or above 75% | Median first year (among fits that reach it) |
|---|---|---|---|---|---|---|
| Fast (exp167) | 0.7 | 78% [67-94] | 96% | 10 / 10 | 10 / 10 | 2035 |
| | **0.6** | **72% [61-85]** | 90% | 10 / 10 | 10 / 10 | 2038-2039 |
| | 0.5 | 66% [55-74] | 83% | 8 / 10 | 10 / 10 | 2042 |
| | 0.4 | 60% [50-66] | 75% | 5 / 10 | 10 / 10 | 2045 |
| Slow | 0.7 | 74% [57-79] | 84% [65-86] | 8 / 10 | 8 / 10 | 2036 |
| | **0.6** | **67% [51-75]** | 76% [58-79] | 8 / 10 | 8 / 10 | 2043 |
| | 0.5 | 60% [47-69] | 70% [52-72] | 0 / 10 | 4 / 10 (by 2050) | 2048 |
| | 0.4 | 54% [43-61] | 63% [48-66] | 0 / 10 | 0 / 10 | never |
| None | 0.7 | 60% [47-72] | 60% [47-72] | 0 / 10 | 0 / 10 | never |
| | **0.6** | **54% [42-63]** | 53% [42-64] | 0 / 10 | 0 / 10 | never |
| | 0.5 | 48% [39-56] | 48% [38-57] | 0 / 10 | 0 / 10 | never |
| | 0.4 | 43% [35-50] | 42% [35-50] | 0 / 10 | 0 / 10 | never |

For a 2040 booster the pattern is the same: at 0.6, slow decline gives 71% in 2041, 77% in 2045 and 82% in 2050 (8 of 10 fits at or above 75% from 2045); no decline gives 54% throughout.

## Observations

1. **Without a decline the booster adds a roughly constant increment and never reaches the goal.** At take 0.6 primary-only VE is 37% and booster VE 54% (increment 17 points, flat 2036-2050); at 0.7 it is 45% to 60% (15 points, as exp149); the increment grows slightly as primary take falls (20 points at 0.4). The highest single fit at any take is 73%.
2. **A slow decline delays the goal by years and shrinks the margin.** At 0.6 primary-only VE rises only from 41% (2036) to 51% (2050), against 44% to 73% under the fast decline, and the median first year at or above 75% moves from 2038-2039 to 2043. At 0.5 only 4 of 10 fits ever get there (about 2048); at 0.4 none do.
3. **Two fits never reach 75% at any take under slow decline: the Hasso `infnum` fits.** At take 0.7 they reach 57-59% (2036), 65-66% (2045) and 69-70% (2050); at 0.6, 51-52%, 58-59% and 61-63%. The other eight fits are at 73-79% (2036) and 82-86% (2045) at take 0.7. These are also the fits whose under-1 VE sits below the ITS band at the 0.6 pin ([exp167](../167_malawi_booster_take_headroom/SUMMARY.md)), so the shortfall is partly a primary-series calibration gap, not only a structure effect.
4. **The 0.6 pin sits on the edge under slow decline.** At 0.6 the 2045 range is 58-79%, with the `age_binned` Hasso fits (79%) and the cohort `infnum+age` fits (75-78%) just at or above the goal and the Hasso `infnum` fits (58-59%) well below; at 0.7 the same eight fits are at 82-86%. A modest change in the take pin therefore moves the slow-decline conclusion more than it moves the fast-decline one.
5. **Prediction check.** Written beforehand: no decline never reaches 75% (confirmed); slow decline reaches it around 2040-2045 at take 0.7 and later or never at 0.6 and below (partly wrong: at 0.7 the median first year is 2036, earlier than predicted, because most fits start close to the goal; at 0.6 it is 2043; at 0.5 about 2048; at 0.4 never).

## Acceptance

Usable as a bound on how much of the Malawi 75% headroom rests on the assumed transmission decline: with a decline as fast as the IRV AFRO core rate the goal is reached within about 3-4 years of a 2035 booster at the 0.6 pin; with a slow decline it is reached late (2043) and only in 8 of 10 fits; with no decline it is not reached at any take in the sweep. Limits: fitted FOI taken to represent 2022, no decline before 2022, constant demography, no importation; VE includes herd effects; maternal-antibody interference is modelled as a reduced take in maternally immune infants (m = 0.43 of the unprotected take, the ROTAHOST top-vs-bottom IgG-quartile seroconversion ratio, exp101; m is fixed, not fitted, and exp164 shows the Malawi ceiling is sensitive to it); booster take 0.85 and coverage 0.89 not varied; the Malawi cohort fits follow the slow decline poorly in mode B (unvaccinated incidence falls to 0.57 of 2022 by 2050 against the assumed 0.66; Hasso fits 0.63-0.65, [exp149](../149_booster_forecast_slow_and_no_decline/SUMMARY.md) observation 5), so the slow-decline VE is slightly pessimistic for the cohort fits; the 10 fits are not independent draws (seeds agree closely within a structure).

## Next

- Vary booster take and coverage (0.85 / 0.89 are conventions): can a better booster compensate for a stalled decline at the 0.6 pin?
- Test sensitivity to the maternal take factor m (0.43 here; exp164 shows the Malawi ceiling depends on it) and rerun the Malawi sweeps.
- Repeat the take and decline sweeps for Bangladesh and India at their own pins, to see whether Malawi's dependence on the decline is unusual.
- Pin the Hasso `infnum` shortfall: refit those structures with the VE anchor weighted so the under-1 VE reaches the ITS band, and see whether the two never-reaching fits then join the others.

## Artifacts

`README.md` (design, prediction), `run.py` (fits; `SCEN=slow|none`), `analyze.py` (tables and figure), `outputs/raw_slow.jsonl` and `outputs/raw_none.jsonl` (per-fit results), `outputs/run_slow.log` and `outputs/run_none.log`, `outputs/headroom_slow_none_table.csv` and `outputs/headroom_slow_none_summary.txt` (tables), `outputs/coverage_rotac_series.csv` and `outputs/forecast_scn_smooth_vx_free_cases.csv` (inputs copied from exp167); `figures/headroom_by_scenario.png`.
