# Exp 177 — Mexico City booster headroom: the cohort fits give a primary series that barely works, so a booster stays far below 75% unless the decline is fast and the horizon long

**Date:** runs 2026-12-11 (local and zebra); SUMMARY written 2026-12-16 (the README and `run.py` were written the same day as the runs; `analyze.py` and the figures were added at close).

**Question.** Does a blind 9-month booster reach 75% under-2 symptomatic VE in Mexico City, a Latin American site with a late first infection (median 195 d) and no 6-11 month symptomatic peak, and how does it compare with India, Malawi and Bangladesh ([exp176](../176_cross_site_booster_synthesis/SUMMARY.md))? Population ODE built from the [exp156](../156_mexico_city_cohort_fit/SUMMARY.md) / [exp159](../159_mexico_wide_bounds/SUMMARY.md) cohort fits (12 fits: `age_binned` and `infnum`, with and without the literature prior, 3 seeds each), `base_beta` re-solved so the unvaccinated median age of first infection is 6.4 months, WUENIC rotavirus coverage, doses at 60 and 120 d, 2035 booster (coverage 0.80, take 0.85), four burden declines (fast -7.66%/yr, mid -4.29%, slow -1.45%, none), course take 0.6 (and 0.5), and a take ceiling (per-dose take 1, booster take 1). A Salinas 2005 trial anchor (RIX4414 efficacy against any rotavirus gastroenteritis 70%, CI 46-84, from the abstract) was added before the runs.

**Result.** **At course take 0.6 no fit reaches 75% in 2036 under any decline (2036 booster VE, median [min-max]: 32% [14-48] fast, 27% [12-40] mid, 21% [9-32] slow, 17% [7-26] none), against 89 / 79 / 75% for India and 72 / 67 / 54% for Malawi at the same pin. The cause is the fitted natural history: Mexico's primary series gives only 22% under-2 VE (fast) and the booster adds 5 to 11 points. Even at per-dose take 1 the median is 55% (fast) and 29% (none). Under fast decline every fit eventually passes 75% (median 2044.5), under mid decline 4 of 12 (2047), under slow and none none do. The direct VE the fits give against the trial window (4.4-12 months) is 21% [7-32] at take 0.6 and cannot reach the trial's 46% lower bound at any take up to 0.9 (36% [15-51]), so the Mexico fits conflict with the trial VE.**

![Under-2 VE by year, primary only (dotted) and with a 2035 booster (solid, median and min-max over 12 fits), four declines, take 0.6 and 0.5](figures/mexico_headroom.png)

2036 under-2 VE with a 2035 booster, m = 0.43, 12 fits (`outputs/mexico_table.csv`, `outputs/mexico_summary.txt`):

| Course take | Decline | Primary only | With booster [min-max] | Increment | 2045 | Fits ever at or above 75% (median first year) |
|---|---|---|---|---|---|---|
| 0.6 | Fast | 22% | 32% [14-48] | +11 | 79% | 12 / 12 (2044.5) |
| | Mid | 18% | 27% [12-40] | +9 | 48% | 4 / 12 (2047) |
| | Slow | 15% | 21% [9-32] | +7 | 26% | 0 / 12 |
| | None | 12% | 17% [7-26] | +5 | 18% | 0 / 12 |
| 0.5 | Fast | 18% | 29% [12-44] | +11 | 73% | 12 / 12 (2045.5) |
| | None | 10% | 15% [6-23] | +5 | 16% | 0 / 12 |

At m = 1 (no maternal reduction of take) and take 0.6 the booster VE is 36 / 30 / 24 / 19% (fast, mid, slow, none), so m moves it by 2 to 4 points here.

![Left: direct VE of any symptomatic rotavirus over 4.4-12 months by course take, against the Salinas trial 70% (CI 46-84). Right: 2036 VE at the take ceiling (per-dose take 1) for m = 0.43 and m = 1](figures/mexico_anchor_ceiling.png)

Take ceiling (per-dose take 1, booster take 1, 2035 booster, 2036 VE, median [min-max], 12 fits):

| Decline | m = 0.43 | m = 1 | Fits at or above 75% in 2036 (m = 1) |
|---|---|---|---|
| Fast | 55% [29-75] | 66% [36-84] | 3 / 12 |
| Mid | 45% [23-63] | 53% [28-72] | 0 / 12 |
| Slow | 36% [17-50] | 42% [21-58] | 0 / 12 |
| None | 29% [14-41] | 35% [18-48] | 0 / 12 |

## Observations

1. **Mexico is the weakest site of the four, and the primary series is the reason.** Primary-only under-2 VE at take 0.6 is 22% (fast) against 52% (India), 44% (Malawi) and 37% (Bangladesh) in exp176. The fitted `sus_after_1` is 1.0 (no protection after a first infection), so a vaccine dose can only advance the infection order; with a late first infection and infrequent repeat protection there is little for the vaccine to remove.
2. **The booster adds less here too.** The increment is +5 to +11 points against +17 to +37 at the other sites.
3. **The two structures disagree by a wide margin.** At take 0.6 (m = 0.43, 2036) `age_binned` fits give 21 / 16 / 12 / 10% (fast, mid, slow, none) and `infnum` fits 43 / 37 / 30 / 24%. The no-prior fits alone (the primary set) give 26 / 23 / 18 / 15% [fast to none]. All are far below 75% so the direction does not depend on the structure; the level does.
4. **The trial anchor is not reachable with these fits.** Direct VE against any symptomatic rotavirus over 4.4-12 months (`anchor.py`, exp163/164 cohort ODE; median [min-max], 12 fits at m = 0.43, takes 0.4-0.9): 21% [7-32] at take 0.6, 36% [15-51] at 0.9; at m = 1 (six fits, takes 0.6, 0.8, 0.9, 1.0) 43% [25-61] at take 1.0. By structure at take 0.6 and m = 1 (no-prior fits only), `age_binned` gives 7% and `infnum` 32-33%. The take that would reach the trial's 70% does not exist inside the model's range, so the take-anchored forecast the README promised was not made; [exp178](../178_mexico_anchored_refit/SUMMARY.md) asks what natural history would be needed.
5. **The take ceiling is not high either.** Even with per-dose take 1 the no-decline VE is 29% (m = 0.43), against 100% at India and 66% at Malawi in exp176. Under fast decline at m = 1, 3 of 12 fits pass 75% in 2036 (66% median).
6. **The decline decides whether a booster ever reaches 75%.** At take 0.6, all 12 fits pass 75% under fast decline but only by 2044-2045, 4 of 12 under mid, none under slow or none. This is the same ordering as elsewhere, from a much lower start.
7. **Prediction check (README).** Wrong: Mexico near Bangladesh (about 70% fast, 55% none) against 32% and 17%; take ceiling about 90% or more under no decline at m = 0.43 against 29%; m changing it by under 5 points against 6 points (none) and 11 (fast); `age_binned` and `infnum` within 5 points against 22 points apart (fast, take 0.6); fast-decline VE inside 60-80% against 32%. Right: no fit reaches 75% under no decline at take 0.6; Mexico does not reach 75% under slow decline at take 0.6. The addendum expectation (anchor VE 30-45% at take 0.6, take 0.85-1 needed for 70%) was wrong in the same direction: 21%, and 70% not reached at any take.

## Acceptance

Usable as a statement of what the exp156/159 natural history implies: with these fits a blind booster does not rescue Mexico, and the fits do not reproduce the trial's primary-series VE, so the Mexico levels are not credible as forecasts, only as a lower bound given a natural history with no protection after first infection. Not usable for point estimates. Limits: the cohort is from the 1990s; the schedule (60 and 120 d) is from the trial abstract; the rollout is started in 2012 (the true introduction was 2007, AK said this does not matter long-term); the course take pin 0.6 is a proxy; Mexico is not in the IRV scope so the four decline rates are assumptions; the 12 fits are not independent draws (exp159 seeds agree to within 0.04 log-lik); `base_beta` is matched to a single statistic (median age of first infection); only `age_binned` and `infnum` structures; the m = 1 anchor run has six fits and four takes only.

## Next

- [Exp178](../178_mexico_anchored_refit/SUMMARY.md): refit with the trial VE as an anchor (done, partial; forecast not run). Mexico work is paused.
- If resumed: forecast the anchored fits (`../178_mexico_anchored_refit/run_forecast.py`), and compare the primary-series VE with other Latin American evidence, since the primary-only VE is the largest gap.

## Artifacts

`README.md` (design, expectation, trial-anchor addendum), `run.py` (forecast runner; env `PERDOSE`, `BT`, `MFIX`, `TAKES`), `anchor.py` (trial-window direct VE by take), `analyze.py` (tables, figures), `outputs/raw_take06_05.jsonl` and `raw_take06_05_m1.jsonl` (takes 0.6 and 0.5 at m = 0.43 and m = 1), `outputs/raw_pd1_bt1_m043.jsonl` and `raw_pd1_bt1_m1.jsonl` (take ceiling), `outputs/anchor_ve_by_take_m0.43.jsonl` and `anchor_ve_by_take_m1.0.jsonl`, `outputs/mexico_table.csv`, `outputs/mexico_summary.txt`, `outputs/coverage_rotac_series.csv`, `outputs/mex_wuenic_rotac_source_row.csv`, run logs; `figures/mexico_headroom.png`, `figures/mexico_anchor_ceiling.png`.
