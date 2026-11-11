# Exp 140 — Booster impact over time with the actual primary rollout series (Malawi, Bangladesh, India; booster from 2035 or 2040)

**Date:** run and written 2026-11-11 (68 fit-by-mode runs locally, 176 s).

**Question.** [Exp139](../139_booster_forecast_2035_2040/SUMMARY.md) assumed every site's primary program was already running at constant coverage in 2022. The IRV coverage file has fixed introduction years: Malawi 2012, India a ramp from 2016, Bangladesh none until 2028. How do the VE and booster results change when the primary program follows that series?

**Method.** Exp139's model, settings and fits, with the primary coverage by calendar year taken from the ROTAC rows of `2024_WUENIC_coverage_estimates_prepped_for_R_model.csv` (copied to `outputs/coverage_rotac_series.csv`): Malawi 18% (2012) then 85–95%; India 4, 13, 35, 53, 82, 83% (2016–2021) then 90–95%; Bangladesh 0 until 41.7% in 2028 and 84% from 2029 (the file's assumed introduction, confirmed as the date to use). The burn-in is unvaccinated at the fitted FOI, held at multiplier 1 until 2022; the program runs year by year from 2012 (annual steps); the blind 9-month booster (take 0.85, coverage = MCV1: 0.89 / 0.96 / 0.97, constant) starts in 2035 or 2040 from the primary-only state. Course take 0.7. The transmission decline is exp139's (mode A: forecast annual rate on transmissibility; mode B: one decay constant per fit so the unvaccinated incidence follows the forecast; the mode-B constants are reused, since the unvaccinated trajectory is unchanged). VE and cumulative cases averted as in exp139 (<2 y symptomatic, forecast vaccine-free cases × change in VE).

**Result.** The booster results are almost unchanged from exp139; the change is in the primary-only VE, mainly for Bangladesh. Mode B, cohort / surveillance fits, medians: primary-only <2 y VE 2022 / 2035 / 2045 is 43 / 53 / 68% (Malawi), 0 / 44 / 58% (Bangladesh; exp139 assumed 39 / 48 / 61), 48 / 65 / 83% (India). Cumulative booster-attributable cases averted by 2050 (thousands; cohort fits / Hasso fits): booster 2035: Malawi 798 / 908, Bangladesh 330 / 402, India 6,518 / 7,995; booster 2040: 475 / 561, 175 / 229, 2,479 / 3,896. These differ from exp139 by −4% to −5% (Malawi, India cohort fits) and +2% to +3% (Bangladesh).

![Mode B: vaccine-free incidence against the forecast, VE, booster increment and cumulative cases averted by year, with the actual primary rollout](figures/booster_over_time_modeB.png)

## Observations

1. **Bangladesh primary-only VE starts at zero and takes about four years to plateau.** No program until 2028; VE reaches about 40% (cohort fits) by 2031 and then rises with the FOI decline to 44% in 2035 and 58% in 2045 (Hasso fit: 31% and 42%).
2. **India and Malawi change little.** India's coverage is about 90% from 2022 and Malawi's has been above 85% since 2013, so the 2022 starting VE (48% and 43%, cohort fits) matches exp139's (49% and 43%). India cohort fits keep the same first-years transient (primary VE jumps from 47% to 59% in 2023), so it is not caused by the steady-state assumption.
3. **Booster VE and increment, mode B, cohort fits** (2035 start, 2036 / 2045): Malawi 78 / 96%, Bangladesh 84 / 99%, India 94 / 100%; first-year increments 24, 41 and 27 points for a 2035 start and 29, 40 and 21 for 2040 (Hasso fits 29–33 for Malawi and India, 41 and 56 for Bangladesh). The increment peaks soon after introduction and falls to about 12–27 points by 2050.
4. **Starting in 2035 rather than 2040 averts 1.7 times (Malawi), 1.9 times (Bangladesh) and 2.6 times (India) as many cases** (cohort fits), as in exp139.
5. **Mode A** (forecast rate on transmissibility) is as in exp139: Bangladesh and India cohort fits drop below 5% of 2022 incidence by about 2036 and 2028, and Malawi's incidence barely falls (0.94 in 2050). Mode A is not a forecast-following scenario and is shown only in `figures/booster_over_time_modeA.png`.
6. **Overall VE is much higher than in the steady-state runs** because transmission falls (user's note): at the 2022 FOI, <2 y VE is 40–50% with the 0.7 take; by 2045 the primary-only VE is 58–83% and with a booster 95–100%.

## Acceptance

Usable for the same purposes as exp139 with the primary rollout built in: Bangladesh's primary-only curve now reflects its 2028 introduction, and the cumulative booster impact by 2050 is robust to that change (within 5%). Not usable as burden estimates, for the reasons in exp139 (smooth group-median decline anchored at 2022, the fitted FOI taken to represent each site before and in 2022, constant take 0.7 and MCV1, constant demography, no importation so near-elimination by the late 2040s, absolute numbers from the forecast's cases). In addition, the ramp uses the ROTAC (completion) series as full-course coverage, and the FOI is held at the fitted value before 2022 (no decline during 2012–2022, which affects Malawi's and India's early program years).

## Next

- Booster coverage from the MMR proxy and time-varying MCV1; fitted rather than common take.
- Archetype choice (exp138) to run one fit family per site.
- Importation or stochasticity for the late years; deaths and DALYs through the IRV pipeline.

## Artifacts

- `run.py` — runs with the coverage series (reuses exp139's mode-B constants); `analyze.py` — as exp139's.
- `outputs/raw_results.jsonl`, `outputs/coverage_rotac_series.csv`, `outputs/forecast_scn_smooth_vx_free_cases.csv`, `outputs/analysis.txt`, `outputs/run_exp140.log`.
- `figures/booster_over_time_modeA.png`, `figures/booster_over_time_modeB.png`, `figures/cumulative_cases_averted_2050.png` — as exp139's.
