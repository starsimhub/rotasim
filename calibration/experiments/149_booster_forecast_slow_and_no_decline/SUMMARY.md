# Exp 149 — Booster impact over time under slow-decline and no-decline burden trajectories

**Date:** run and written 2026-11-12 (locally; slow 460 s, no decline 101 s).

**Question.** [Exp140](../140_booster_forecast_rollout_series/SUMMARY.md) projected booster impact to 2050 with burden falling at the IRV vaccine-free forecast rates (−7.66%/yr Bangladesh and India, −4.29%/yr Malawi). How much of the booster benefit, and of the benefit of starting in 2035 rather than 2040, depends on that fast decline? Same simulation under the IRV "slow" group rate (−1.45%/yr) and under no decline.

**Method.** Exp140 unchanged except the burden trajectory (`run.py`, `SCEN=slow|none`): the same 36 fits per site, rollout by the IRV ROTAC series, FOI held at the fitted value until 2022, blind 9-month booster (take 0.85, MCV1 coverage) from 2035 or 2040, course take 0.7. Slow: mode A applies (1 − 0.0145)^(t − 2022) to transmissibility; mode B (headline) uses an exponential decay constant fitted per fit so the unvaccinated <2 y symptomatic incidence follows 2022 incidence × (1 − 0.0145)^(t − 2022 + 0.5). No decline: transmission constant. Cases averted = vaccine-free cases (ages 0–1, IRV 2022 values carried forward at the scenario rate) × (VE with booster − VE primary only), accumulated from the booster start year (`analyze.py`).

**Result.** Slower decline means much more benefit from the booster. Booster 2035, cumulative cases averted by 2050 (thousands; cohort / surveillance fits, Hasso in brackets): Malawi 798 fast, 1,428 slow, 1,135 none; Bangladesh 330 fast, 967 slow, 1,144 none; India 6,518 fast, 32,623 slow, 42,657 none. With no decline the booster increment stays at its starting size instead of shrinking as incidence nears zero.

![Cumulative booster-attributable cases averted by 2050 under fast, slow and no decline](figures/cumulative_cases_averted_by_scenario.png)

![Slow decline, mode B: incidence, VE and cumulative cases averted over time](figures/booster_over_time_slow_modeB.png)

![No decline: incidence, VE and cumulative cases averted over time](figures/booster_over_time_no_decline.png)

## Observations

1. **Cumulative averted by 2050 (thousands), cohort fits, booster 2035 / 2040:** Malawi fast 798 / 475, slow 1,428 / 968, none 1,135 / 777; Bangladesh 330 / 175, 967 / 639, 1,144 / 781; India 6,518 / 2,479, 32,623 / 21,281, 42,657 / 28,908. Hasso fits are within about 12% of the cohort fits except under no decline in Malawi (1,450 against 1,135 for a 2035 booster) and India (35,473 against 42,657) (`outputs/analysis.txt`).
2. **Benefit of starting five years earlier is smaller when burden stays high.** Ratio 2035 / 2040: fast 1.7 (Malawi), 1.9 (Bangladesh), 2.6 (India); slow 1.48, 1.51, 1.53; none 1.46, 1.46, 1.48 (cohort fits).
3. **Booster increment (<2 y symptomatic VE, booster minus primary only), cohort fits, first year / 2050 for a 2035 start:** no decline Malawi 15 / 15, Bangladesh 26 / 27, India 34 / 31 (these match the steady-state values of exp138: +16–21, +27.5, +31); slow Malawi 24 / 28, Bangladesh 28 / 32, India 35 / 33; fast (exp140) Malawi 24 / 13, Bangladesh 41 / 27, India 27 / 3.
4. **VE levels.** Primary-only VE in 2045 (cohort fits): no decline Malawi 45%, Bangladesh 35%, India 49%; slow 57, 38, 53; fast 68, 58, 83. With a 2035 booster in 2045: no decline 60, 62, 79; slow 84, 70, 85; fast 96, 99, 100.
5. **Malawi cohort fits do not follow the slow path in mode B.** Model unvaccinated incidence stays near 1.0 until about 2030 and then falls to 0.56 by 2050, against the assumed 0.66; Bangladesh and India track the assumed decline within a few percent and the Malawi Hasso fits track it more loosely. This is the same behaviour as exp140 (mode B follows less well for Malawi), so the Malawi slow-scenario case counts, which multiply the assumed burden by the model's VE increment, are less secure than the other two sites.
6. **Slow mode A** (decline applied to transmissibility, `analysis.txt`) gives lower VE than mode B (Malawi 2045 primary-only 46% against 57%) because incidence falls less than the assumed rate; mode A is not used for cases averted.

## Acceptance

Usable as the sensitivity of booster impact to the assumed burden trajectory (fast, slow, none) under this model, for Bangladesh and India; Malawi's cohort fits only loosely follow the slow path. Not a forecast: transmission decline is a rate assumption, absolute case counts depend on the IRV 2022 vaccine-free <2 y case numbers carried forward at the scenario rate, and cases averted multiply those counts by the change in VE, so any bias in the model's VE level carries straight through. Conditional on exp140's assumptions: constant take and MCV1, FOI constant before 2022, ROTAC coverage as full-course coverage, no importation (near-elimination is not reached at these rates), common course take 0.7, and unchanged fits (not the new literature-prior fits of exp146–148). Bangladesh has one Hasso fit.

## Next

- Rerun on the literature-prior infnum fits of exp146–148 once they finish.
- Use MCV1 and MMR-proxy booster coverage in place of the blind MCV1 rule.
- Smoother decline path (or importation) for the late years and for Malawi.

## Artifacts

- `run.py` (`SCEN=slow|none`), `analyze.py`; `outputs/raw_slow.jsonl`, `outputs/raw_none.jsonl`, `outputs/analysis.txt`, `outputs/run_slow.log`, `outputs/run_none.log`, copies of `coverage_rotac_series.csv` and `forecast_scn_smooth_vx_free_cases.csv`.
- `figures/cumulative_cases_averted_by_scenario.png` (fast from exp140, slow, none), `figures/booster_over_time_slow_modeB.png`, `figures/booster_over_time_no_decline.png` (rows: sites; columns: incidence index, VE with and without booster, cumulative cases averted).
