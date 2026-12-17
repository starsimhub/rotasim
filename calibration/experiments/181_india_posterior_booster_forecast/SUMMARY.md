# Exp 181 — India booster VE across posterior draws (provisional): median matches exp176 (89 / 78 / 75%), but 90% intervals are 35-39 points wide under slow and no decline and only 47% of draws reach 75% with no decline

**Date:** README 2026-12-15; forecast run 2026-12-15 (zebra, 180 tasks, 2052 s); analysis and write-up 2026-12-17. Provisional: the draws come from the 3000-step exp180 flat-prior samples, before the chains were extended to 8000 steps, and the chains had not converged.

**Question.** How much of the spread in India's booster VE comes from uncertainty in the Vellore/TN cohort natural-history parameters? Exp176 reported India medians over 10 point fits (89 / 79 / 75% under fast / slow / no decline, range 51-93%) that were not draws from anything. Here 60 draws from the [exp180](../180_india_cohort_mcmc/SUMMARY.md) flat-prior posterior go through the same population forecast (exp177 `run.py`).

**Method.** 60 draws (seed 1811, `outputs/draws_flat.json`), each run with India's schedule (doses 42/70/98 d, ROTAC coverage), course take pinned at 0.6 (the sampled take is not used; its median in the draws is about 0.69), booster take 0.85, m = 0.43, 2035 blind 9-month booster; fast (-7.66%/yr), slow (-1.45%/yr) and no decline (`run_forecast.py`; `analyze.py` computes VE = 1 - incidence under 2 with the intervention / without).

**Result.** **The posterior-draw medians reproduce exp176's India medians (2036 booster VE 89% fast, 78% slow, 75% no decline), but parameter uncertainty alone gives a 90% range of 77-98% (fast), 58-93% (slow) and 52-91% (no decline). Under no decline 47% of draws reach 75% in 2036 (68% under slow, 97% under fast), so whether India crosses 75% with no decline is not settled by the cohort data. The booster adds a median +35 points (+36 slow, +24 fast) to a primary-only VE of 41% (45%, 67%).**

![2036 under-2 VE by draw, primary only and with the 2035 booster, by decline, and rank correlation of booster VE with the sampled parameters (no decline)](figures/booster_ve_draws.png)

2036 under-2 symptomatic VE over 60 draws (`outputs/forecast_summary.txt`, `outputs/ve_by_draw.csv`):

| Decline | Primary only, median (90%) | With booster, median | 50% interval | 90% interval | Draws at or above 75% |
|---|---|---|---|---|---|
| Fast | 67% (47-78) | 89% | 87-95 | 77-98 | 97% |
| Slow | 45% (31-53) | 78% | 73-86 | 58-93 | 68% |
| None | 41% (29-49) | 75% | 68-82 | 52-91 | 47% |

In 2045 the booster VE medians are 100%, 81% and 73% (fast, slow, none), with 100%, 70% and 43% of draws at or above 75%.

## Observations

1. **The median is the same as the exp176 point-fit median; the new information is the width.** Exp176's India fits ranged 51-93% under fast decline and 53-82% under no decline; the posterior draws range 52-91% (90% interval) under no decline. Parameter uncertainty is therefore as large as the spread across independently chosen fits.
2. **Whether India reaches 75% is open under no decline and slow decline.** 47% and 68% of draws cross 75% in 2036, and the median sits at 75% (no decline) and 78% (slow). Only under fast decline is the answer clear (97%).
3. **Booster increment is stable across draws; the baseline is not.** Median increment +35 (none), +36 (slow), +24 (fast, because primary-only VE is already 67% and the ceiling is near). The spread in the with-booster VE is mostly spread in what natural immunity and transmission do to the unvaccinated comparison.
4. **What drives the spread (Spearman over 60 draws, 2036 booster VE, no decline):** `log_base_beta` +0.77, `sus_r2` -0.68, `sus_after_1` -0.57, `p_symp_order2` +0.49, `sus_r3` -0.35; the order is the same under slow and fast decline (`base_beta` +0.74 to +0.80). These correlations are marginal; in the exp180 posterior `base_beta` is correlated with `sus_r2` and `sus_r3` (-0.58), so they are not separate effects. Lower susceptibility after infection and a higher transmission level (higher incidence in the unvaccinated comparison) give higher VE.
5. **Fast-decline calibration is fine here.** The decay constant `k` fitted to the -7.66%/yr path is 0.009-0.048 (median 0.026, bound 0.5, never near it), squared error median 0.29, maximum 0.61; no infeasible runs among the 180 tasks. This is not the problem seen with the exp174 high-`base_beta` refits.
6. **Prediction check (README, stated before running).** (1) Median within 10 points of exp176 (89 / 79 / 75): right (89 / 78 / 75). (2) 90% interval at least 20 points under slow and none: right (35, 39). (3) Over 80% of draws at or above 75% under fast decline, 30-70% under none: right (97%, 47%). (4) The spread is driven by `sus_r2`/`sus_r3` and the P(symptomatic) parameters and not `base_beta` alone: partly wrong. `base_beta` has the largest rank correlation (+0.77), `sus_r2` and `sus_after_1` follow, `p_symp_order2` is fourth (+0.49) and `sus_r3` is weaker (-0.35), although the ridge confounds `base_beta` with `sus_r2`/`sus_r3`.

## Acceptance

Usable as a directional statement: with course take 0.6 a blind 9-month booster is expected to reach about 75% under-2 VE in India with no decline (median 75%, 52-91% for the 90% interval from cohort uncertainty alone) and clearly does with a fast decline; the width of that interval is the main message for EDGE. Provisional: the draws come from non-converged 3000-step chains (exp180 R-hat above 1.2), only the flat prior was run (no litprior sensitivity), course take is pinned at 0.6 instead of the sampled values, `base_beta` is the Vellore cohort's value used for all of India, the decline scenarios are assumptions, and the composite likelihood is probably too narrow. The 6-month versus 9-month comparison from the same draws is in [exp186](../186_india_6month_booster/SUMMARY.md).

## Next

- [Done] [Exp184](../184_india_profile_likelihood_booster_ve/SUMMARY.md) replaces the non-converged posterior with profile likelihoods along the poorly identified parameters; [exp185](../185_ecuador_age_data_profile_scoring/SUMMARY.md) adds age data from rural Ecuador (data-compatible no-decline median 62-64%, lower than the 75% here).
- Optional: rerun on the 8000-step draws and the litprior posterior; second pass at take 1.

## Artifacts

`README.md` (design, predictions), `run_forecast.py` (draws to exp177 forecast; env `PRIOR`, `NDRAW`, `SEED`), `analyze.py` (VE by draw, share at or above 75%, rank correlations, figure), `outputs/draws_flat.json` (the 60 draws), `outputs/raw_post_flat.jsonl` (raw forecast records), `outputs/ve_by_draw.csv`, `outputs/forecast_summary.txt`, copied inputs (`coverage_rotac_series.csv`, `forecast_scn_smooth_vx_free_cases.csv`); `figures/booster_ve_draws.png`.
