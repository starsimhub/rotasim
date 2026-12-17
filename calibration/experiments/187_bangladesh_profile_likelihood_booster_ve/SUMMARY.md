# Exp 187 — Bangladesh profile likelihoods: booster VE stays low (median 40% with no decline, no fit at 75%) except where `sus_r2` is pushed toward zero

**Date:** fits and forecasts run 2026-12-16 to 17 on zebra (take 0.9 forecasts rerun 2026-12-17 after a crash); written 2026-12-17.

**Question.** [Exp184](../184_india_profile_likelihood_booster_ve/SUMMARY.md) found India's booster VE moves 24-33 points along flat profiles. [Exp176](../176_cross_site_booster_synthesis/SUMMARY.md) gave Bangladesh the lowest VE when the decline slows (median 55% with no decline). Is that robust to the unidentified natural-history parameters, or can they bring Bangladesh to India's level?

**Result.** **At the forecast pin (take 0.6) no one of the 28 profile fits reaches 75% under no decline or slow decline (no decline 24-64%, median 40%; slow median 42%), and 4 of 28 reach it under fast decline (median 50%). Parameter uncertainty moves Bangladesh's VE by 17 to 27 points along three of four profiles, but upward only when `sus_r2` is pushed toward zero (64% at 0, 55% at 0.17, both within 1 log-lik) or `sus_after_1` toward 0.1 to 0.25 (rejected). The conclusion that Bangladesh is the site with the least headroom survives.**

![Profile log-likelihood and 2036 under-2 booster VE along four Bangladesh profiles at take 0.6](figures/profiles.png)

**Stage 0 (take profile, all other parameters refitted; `outputs/stage0_take_table.csv`).**

| Course take | Log-lik cost vs 0.985 | PROVIDE anchor Y1 / Y2 | VE none | VE fast |
|---|---|---|---|---|
| 0.6 | -5.15 | 0.256 / 0.372 | 36% | 43% |
| 0.75 | -2.67 | 0.347 / 0.457 | 38% | 44% |
| 0.9 | -1.12 | 0.400 / 0.496 | 36% | 44% |
| 0.985 | 0.00 | 0.464 / 0.493 | 33% | 61% |

**Profiles at take 0.6 (28 refits, `outputs/profile_table_take0.6.csv`, `outputs/analysis_summary.txt`):**

| Profile | Within 2 of best | VE none, all 7 points | VE none within 2 | VE fast within 2 |
|---|---|---|---|---|
| `p_symp_order2` | 4 / 7 | 24-41% | 24-41% | 41-51% |
| `sus_after_1` | 3 / 7 (0.7 to 1.0 plus 0.55) | 34-50% | 34-50% | 40-99% |
| `sus_r2` | 7 / 7 | 37-64% | 37-64% | 40-84% |
| `sus_r3` | 7 / 7 | 36-55% | 36-55% | 41-61% |

Cost at 0.6 exceeded 5, so `sus_after_1` and `sus_r2` were repeated at take 0.9 (9 usable of 10 fits; `outputs/profile_table_take0.9.csv`): VE none 38-44% along `sus_after_1`, 35-75% along `sus_r2` (75% only at `sus_r2` = 0, 3.4 log-lik below the best).

## Observations

1. **Bangladesh stays low.** Across the 28 refits the median no-decline VE is 40% (India's exp184 median was 62%, exp185 within-4 median 64%), and none reaches 75%. Under slow decline the median is 42%.
2. **Take does not change the booster VE much.** Between take 0.6 and 0.9 the no-decline VE is 36% at both, because the booster gain is paired with a larger primary effect; take mostly matters for the anchor fit (the PROVIDE Y1 anchor 0.489 is reached only near 0.985).
3. **`sus_r2` matters most.** Lowering `sus_r2` toward 0 (no protection after a second infection) raises VE to 55-64% under no decline at no cost to the fit. In India `sus_r2` and `sus_r3` both moved VE by 25-33 points; in Bangladesh `sus_r3` moves it by 19 points and `sus_after_1` by 16 within the supported range.
4. **`p_symp_order2` is identified** (high values cost 3-8 log-lik at take 0.6).
5. **Data problems.** Six forecast records (one `sus_after_1` = 0.1 point at take 0.9, three trajectories each) failed in the ODE solve and are shown as missing; one take-0.9 refit (`sus_r2` grid point 2) returned a degenerate log-lik of +6016 and was excluded. The take-0.9 forecast was first lost to an uncaught solver error and rerun after `run_forecast.py` was changed to catch per-fit failures.
6. **Prediction check (README).** (1) Within 2 at 5 or more of 7 grid values for `sus_r2`, `sus_r3`, `p_symp_order2`: right for the first two, wrong for `p_symp_order2` (4 / 7); `sus_after_1` at most 4 / 7: right (3 / 7). (2) Cost of take 0.6 at least 5: right (5.15). (3) Refitted anchor below target at every point: nearly right (Y1 always below 0.489; Y2 above 0.426 at 4 of 28 points, up to 0.438). (4) VE none range at least 15 points along each profile, median below 55%: right (16-27 points, median 40%). (5) At most 20% reach 75% under no decline: right (0%); at least 70% under fast: wrong (14%). Stage 0: cost falls monotonically with take: right; at least 5 at 0.6 and under 2 at 0.9: right; booster VE (no decline) rising by at least 10 points between 0.6 and 0.9: wrong (36% to 36%).

## Acceptance

Usable for the directional question: parameter uncertainty alone does not lift Bangladesh to India's VE; it also does not push it far below, since the range is 24-64% at the pin. Not usable for point estimates: one structure (infnum), DE refits may be short of the optimum, one forecast seed, the take-0.9 set is partial (two profiles, 9 fits), and the cohort-fitted `base_beta` is the 2022 force of infection. The conclusion also depends on the PROVIDE anchor, which the fits reach only at take near 0.98.

## Next

- A Bangladesh fit with Ecuador-style older-age data (none available) or a longer birth cohort would address `sus_r2`.
- Run the remaining take-0.9 profiles (`sus_r3`, `p_symp_order2`) if take matters for the final forecast pin.

## Artifacts

`README.md`, `profile_fit.py`, `run_forecast.py` (catches failed solves), `analyze.py`, `drive.sh`; `outputs/profile_fits_stage0.jsonl`, `outputs/profile_fits_take0.6.jsonl`, `outputs/profile_fits_take0.9.jsonl`, `outputs/raw_profile_fits_*.jsonl`, `outputs/stage0_take_table.csv`, `outputs/profile_table_take0.6.csv`, `outputs/profile_table_take0.9.csv`, `outputs/analysis_summary.txt`, `outputs/cost.txt`; `figures/profiles.png`.
