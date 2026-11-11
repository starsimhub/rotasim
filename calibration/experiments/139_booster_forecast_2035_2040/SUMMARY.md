# Exp 139 — Booster impact over time with declining force of infection, 2022–2050 (Malawi, Bangladesh, India; booster from 2035 or 2040)

**Date:** run and written 2026-11-11 (68 fit-by-mode runs locally, 563 s).

**Question.** Exp103–138 reported steady-state VE and booster increments at a fixed FOI. Incidence is declining. If transmission declines at the rate in the IRV project's vaccine-free burden scenario, how do <2 y symptomatic VE, the booster increment and cumulative cases averted evolve to 2050 for a blind 9-month booster introduced in 2035 or 2040?

**Method.** (`run.py`.) The pop_model_hist ODE (exp106) with a calendar timeline. Burn-in of 60 years at the fitted FOI (multiplier 1) = 1 Jan 2022, then yearly steps to 2050 with `base_beta` falling continuously. Three scenarios per fit: unvaccinated (counterfactual), primary only (assumed already at steady state in 2022), and primary plus a blind 9-month booster (take 0.85, coverage = MCV1) started in 2035 or 2040 from the primary-only state. Common course take 0.7; coverage Bangladesh 1.0 (trial setting), India 0.92, Malawi 0.89 (WUENIC 2024); MCV1 0.96 / 0.97 / 0.89; constant demography. Fits: all of exp137's (Malawi 10, Bangladesh 13, India 10; cohort or surveillance fits and Hasso-curve fits). Rates are the group medians of `generate_burden_scenarios.R` (`scn_smooth_vx_free_cases.csv`, copied to `outputs/forecast_scn_smooth_vx_free_cases.csv`): −7.66% per year for Bangladesh and India (SEARO group), −4.29% for Malawi (AFRO core), anchored 2022 = 1. Two ways to apply them: **Mode A** applies the rate to transmissibility (`base_beta` multiplier (1 + rate)^(t − 2022)); **Mode B** applies one exponential decay constant per fit, chosen by least squares so the unvaccinated model's <2 y symptomatic incidence follows the same annual rate. VE = 1 − incidence ratio to the unvaccinated run at the same year (<2 y symptomatic, mid-year), shown while unvaccinated incidence is at least 5% of 2022. Absolute cases averted = forecast vaccine-free cases (ages 0–1) × (VE with booster − VE primary only), cumulated from the booster start; mode B only.

**Result (mode B).** VE rises with falling FOI, both without and with the booster: primary-only <2 y VE goes from 43 / 39 / 49% (Malawi / Bangladesh / India cohort fits, 2022) to 51 / 48 / 63% in 2035 and 65 / 61 / 81% in 2045. The booster increment does not rise: it is 24–45 points in the first years after introduction and then falls to about 13–25 points by 2050 as primary VE and the booster-boosted VE both approach 100% and incidence approaches elimination. Cumulative booster-attributable cases averted by 2050 (<2 y, median over fits; thousands): booster 2035 Malawi 832 (cohort fits) / 942 (Hasso), Bangladesh 322 / 395, India 6,882 / 8,192; booster 2040 Malawi 500 / 585, Bangladesh 166 / 221, India 2,649 / 4,040. Starting in 2035 rather than 2040 averts 1.7 times (Malawi), 1.9 times (Bangladesh) and 2.6 times (India, cohort fits) as many cases.

![Mode B: vaccine-free incidence against the forecast, VE, booster increment and cumulative cases averted by year, by site](figures/booster_over_time_modeB.png)

![Mode B: cumulative booster-attributable cases averted by 2050](figures/cumulative_cases_averted_2050.png)

## Observations

1. **Mode B tracks the forecast in Bangladesh and India, not in Malawi.** The unvaccinated incidence index (2022 = 1) in 2035 / 2050 is 0.41 / 0.08 (Bangladesh cohort fits) and 0.37 / 0.08 (India cohort) against the forecast 0.35 / 0.11; for Malawi it is 0.88 / 0.17 (cohort) and 0.68 / 0.22 (Hasso) against 0.57 / 0.29. A single exponential decline in transmissibility produces a lagged then accelerating incidence decline in a high-FOI setting (the incidence is saturated at first), so the model's Malawi path is above the forecast until about 2046 and below it after.
2. **Mode A (rate applied to transmissibility) behaves very differently by site.** Bangladesh cohort fits fall below 5% of 2022 incidence by a median of 2036 (range 2024–2042) and India cohort fits by 2028 (2026–2030): transmission dies out well before the forecast incidence does (0.10 in 2035 against 0.35). Malawi's incidence barely moves (0.94 in 2050 for the cohort fits, against 0.29 forecast). Mode A VE and increments are therefore reported only while incidence is at least 5% of 2022, and the forecast scaling for cumulative cases is not applied to it (`figures/booster_over_time_modeA.png`).
3. **VE with the booster in mode B**, medians (cohort fits / Hasso fits): booster from 2035, year 2036 / 2045: Malawi 76 / 79% and 95 / 92%, Bangladesh 88 / 80% and 100 / 99%, India 93 / 88% and 100 / 99%. The first-year increment is 24 / 30 points (Malawi), 40 / 45 (Bangladesh), 28 / 34 (India) for a 2035 start, and 29 / 32, 39 / 55, 22 / 31 for 2040 (2041 values).
4. **Why the increment falls late.** Once primary VE is high and incidence is a few percent of 2022, the booster has little left to remove; the late increments rest on near-zero incidence ratios and a model with no importation or stochastic extinction. Late-years VE and increments should not be quoted.
5. **Median age of first infection rises with the decline (mode B, unvaccinated):** Malawi cohort fits 5.6 months (2022), 9.0 (2035), 29.0 (2050); Bangladesh 7.5, 19.6, beyond 36; India cohort 19.8, 35.5, beyond 36. Hasso fits are younger throughout (India 5.4, 12.0, 22.0), so the age shift reaches them later.
6. **Hasso-curve fits give larger cumulative impact than the cohort fits** (by 13–53% in the medians above) with a wide range in India (7.8–13.5 million for a 2035 start).
7. **Start transient.** Steps from steady state show a first-years transient in some fits (India cohort fits' primary VE jumps from 47 to 59% between 2022 and 2023 in mode B). Not diagnosed.

## Acceptance

Usable as an illustration of the direction and rough size of booster impact under a declining FOI with the current VE model: VE rises, the increment peaks soon after introduction and falls, and an earlier start averts about 1.7–2.6 times as many cases. Not usable as burden estimates: the rate is the IRV scenario's group median applied as a smooth decline from 2022 (and mapped to transmissibility rather than incidence), the 2022 fitted FOI is assumed to represent 2022 for every site, the primary program is assumed to be at steady state in 2022 with constant coverage and take (0.7), demography is constant, VE is population-level including herd effects, the model reaches near-elimination without importation, and the absolute numbers apply the model's relative impact to the forecast's cases. Mode A is not a valid forecast-following scenario. Conditional on the exp103/106 population model, `m = 0.43`, and exp137's fits (Bangladesh Hasso is a single fit).

## Next

- Primary rollout timing (actual introduction year and ramp per country), booster coverage via the MMR proxy, and fitted rather than common take.
- A smoother or piecewise decline path for Malawi so the model incidence follows the forecast.
- Importation or stochasticity to avoid model elimination in the late 2040s; deaths and DALYs through the IRV pipeline.
- Archetype choice (exp138) so each site is run with one fit family.

## Artifacts

- `run.py` — time-dependent runs (loads exp135/137 fits); `analyze.py` — VE, increments, cumulative cases averted, figures.
- `outputs/raw_results.jsonl` (all fits, both modes: burn-in incidence, yearly snapshots per scenario, fitted decay constants), `outputs/forecast_scn_smooth_vx_free_cases.csv` (copy of the IRV scenario file), `outputs/analysis.txt` (all quoted numbers), `outputs/run_exp139.log`.
- `figures/booster_over_time_modeA.png`, `figures/booster_over_time_modeB.png` — rows Malawi, Bangladesh, India; columns vaccine-free incidence (model against forecast), VE, increment, cumulative averted (mode B); solid = cohort / surveillance fits, dashed = Hasso-curve fits. `figures/cumulative_cases_averted_2050.png` — mode B totals.
