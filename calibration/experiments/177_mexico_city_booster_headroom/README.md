# Exp 177 — Mexico City added to the booster arc: headroom under four burden declines, take = 1 ceiling and the maternal-take dependence

**Date:** 2026-12-11 (written before any run).

**Question.** AK asked for a Latin American site with a very different age distribution of infection. Mexico City (cohort `datM`, Velazquez/Lewnard, weekly follow-up, median age at first infection about 195 d, no 6-11 month symptomatic peak) is the only Americas site with a fitted natural history ([exp156](../156_mexico_city_cohort_fit/SUMMARY.md), [exp159](../159_mexico_wide_bounds/SUMMARY.md)). Does a blind 9-month booster reach 75% under-2 symptomatic VE there, and how does Mexico compare with India, Malawi and Bangladesh ([exp176](../176_cross_site_booster_synthesis/SUMMARY.md))?

**Inputs and decisions.**
- **Fits:** the exp156 cohort fits, `age_binned` and `infnum`, no-prior (3 seeds each; primary) and with-prior (3 seeds each; secondary), used as population ODE ridges in the same format as the Bangladesh and India cohort ridges (`age_binned`: `p_symp_age`, order multipliers 1; `infnum`: order multipliers fitted, age term 1).
- **`base_beta`:** the cohort fit imposes the force of infection, so its `base_beta` (0.05, the lower bound) is not identified in the population model. For each fit it is re-solved so the unvaccinated population ODE has a median age of first infection of 195 d (6.4 months), the observed cohort median. Test run before this README: the unmatched `base_beta` 0.05 gives 7.6 months, and transmission does not go extinct.
- **Demography:** birth 26.8 and death 5.81 per 1,000 (AK, World Bank midpoint, exp156).
- **Primary coverage:** the WUENIC ROTAC series for Mexico (IRV coverage file `2024_wuenic_coverage_rotac.csv`: 90% in 2010, 71-72% in 2016 to 2019, 84% in 2022, 80% in 2024, rising to 95% by 2040); the programme began in 2007, which the model approximates by starting the rollout in 2012. **Booster coverage:** MCV1 2024 = 0.80 (WUENIC), as for the other sites (their MCV1 2024 values).
- **Dose schedule:** 60 and 120 d (Rotarix at 2 and 4 months, from general knowledge, NOT checked against a source).
- **Burden decline:** Mexico is not in the 44-country IRV scope, so it has no group rate. It is run under all four rates, fast -7.66%/yr, mid -4.29%/yr, slow -1.45%/yr and none, the first three being the IRV group-median rates (the decline is an uncertain input throughout the arc). Decay constant `k` searched on 0 to 0.5 as in exp175.
- **Take:** course take 0.6 as the common pin (a proxy; no Mexico-specific trial pin) and 0.5 alongside; take ceiling per-dose take 1 with m = 0.43 and m = 1, booster take 1, as in exp176. Booster take 0.85 otherwise, 2035 booster, `m` = 0.43.

**Expectation (stated before running).**
- The median age of first infection (6.4 months) is close to Bangladesh's and Malawi's fitted values (5.5 to 7), so the Mexico VE sits near Bangladesh under the same take: 2036 booster VE at take 0.6 of about 70% under fast decline and about 55% under none (Bangladesh 73% and 55%). It is not like India's (median age 17-20 months, 89% fast).
- Mexico's weak fitted natural immunity (`sigma` 1.0 / 0.72 / 0.72) and short maternal duration (48 d) mean a small maternal effect: the take = 1 ceiling is high (about 90% or more with no decline at m = 0.43) and m changes it by under 5 points.
- Under no decline no fit reaches 75% at take 0.6.
- `age_binned` and `infnum` give VE within 5 points of each other.
- Wrong if Mexico reaches 75% under slow decline at take 0.6, or if the take 0.6 VE under fast decline is outside 60 to 80%.

**Caveats.** The Mexico cohort was followed in the 1990s, so the fits describe pre-vaccine transmission; the current programme and burden are not modelled beyond coverage. No VE anchor for Mexico: the primary series is not checked against any VE number here (the proxy Bolivia and El Salvador VEs, 66-77% against hospitalisation, are not on the same footing as the model's under-2 symptomatic VE). The rollout starts in 2012 with 2007 as the true introduction. Point fits, six fits per variant and not independent draws. The `base_beta` matching uses only the median age of first infection.

## Addendum (2026-12-11, written before the anchor run): trial anchor and schedule

AK (2026-12-11) asked to use Salinas et al. 2005 (PMID 16148848; RIX4414 in Brazil, Mexico and Venezuela, 2155 infants, 2 doses at 2 and 4 months, followed to 1 year) as the VE anchor and to take the Rotarix schedule, noting that both Rotarix and RotaTeq are used in Mexico. The abstract (Europe PMC; full text not read) gives, from 15 days after dose 2: efficacy against any rotavirus gastroenteritis 70% (95% CI 46-84) in the highest-dose group (10^5.8 ffu), against severe 86% (63-96), against hospitalisation 79% (48-92) for the pooled vaccine groups; IgA seroconversion 61-65%. The schedule 60 and 120 d is confirmed by the trial. AK also said the rollout could start in 2007, the true introduction, but that it does not matter for long-term impact; the runs keep 2012 and the SUMMARY will say so.

**Anchor definition (`anchor.py`).** The exp163/164 maternal-aware cohort ODE (`cf_ve.solve_arms`) with the exp156 no-prior Mexico fits, doses 60 and 120 d, m = 0.43; direct VE of detected symptomatic (any rotavirus gastroenteritis, `ve_det`) over age 4.4 to 12 months (15 d after dose 2 to 1 year), compared with 70% (46-84). Severe VE (`ve_sev`, a fixed-shape layer, exp162/166) is reported alongside, not fitted. The trial is multi-country (Brazil, Mexico, Venezuela), one highest-dose group, one year of follow-up, an outcome that mixes strains (G1 50%, G9 40%); it is a Latin American anchor, not a Mexico-only one.

**Expectation (before running).** As at the other sites, VE at the 0.6 pin is well below the trial: 30 to 45% over 4.4 to 12 months; the course take needed to reach 70% is about 0.85 to 1, and the lower end of the CI (46%) at about 0.6 to 0.7. The seroconversion rate (61-65%) supports 0.6, so a take of 0.9 or more would be a model-structure statement (trial VE above what seroconversion implies). Wrong if the VE at 0.6 is already inside 46 to 84%.

**Use in the forecast.** The Mexico headroom is reported at the 0.6 pin (seroconversion) and at the anchored take (smallest take that reaches the trial point 70%, capped at per-dose take 1), as for India and Bangladesh with fitted takes.
