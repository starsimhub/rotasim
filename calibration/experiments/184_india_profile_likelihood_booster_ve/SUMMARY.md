# Exp 184 — India profile likelihoods: the cohort data are flat along four natural-history parameters while the 2036 booster VE moves 24 to 33 points along each

**Date:** fits and forecasts run 2026-12-15 on zebra; written 2026-12-17.

**Question.** The India booster forecast has a stable centre (median 2036 under-2 VE 89 / 78 / 75% under fast / slow / no decline) but a wide spread across posterior draws (5-95%: 52-91% under no decline; [exp181](../181_india_posterior_booster_forecast/README.md)). Is the spread real, i.e. does booster VE change along the likelihood profile of each poorly identified parameter once the other parameters are refitted? Or do the other parameters compensate along the ridge? The MCMC ([exp180](../180_india_cohort_mcmc/README.md), [exp183](../183_india_cohort_mcmc_take_fixed/README.md)) did not converge, so profiles are the uncertainty tool.

**Result.** **It is real. Along each profile the 2036 booster VE with no decline spans 24 points (`p_symp_order2`), 25 (`sus_r2`), 26 (`sus_after_1`) and 33 (`sus_r3`) among grid points within 2 log-lik of the best, while the refitted Tamil Nadu anchor VE stays at 0.32-0.36. The cohort data do not tell these parameters apart, and the booster forecast depends on them. The ordering fast > slow > none holds at every grid point.**

![Profile log-likelihood and 2036 under-2 booster VE by decline scenario along four India profiles](figures/profiles.png)

Course take 0.6, 7 grid values per parameter, 28 refits (differential evolution, other 11 parameters free, warm start at the best exp180 sample), 2035 booster at take 0.85 (`outputs/profile_summary.txt`, `outputs/profile_table.csv`):

| Profile | Grid points within 2 log-lik of best | VE none, those points | Fast | Slow | Anchor VE |
|---|---|---|---|---|---|
| `p_symp_order2` | 4 / 7 (0.0 to 0.5) | 48-73% (24 pts) | 64-91% | 52-77% | 0.32-0.35 |
| `sus_after_1` | 5 / 7 (0.4 to 1.0) | 58-84% (26 pts) | 68-96% | 61-88% | 0.34-0.36 |
| `sus_r2` | 7 / 7 | 51-76% (25 pts) | 63-93% | 53-83% | 0.35 |
| `sus_r3` | 7 / 7 | 49-82% (33 pts) | 62-93% | 53-85% | 0.33-0.36 |

## Observations

1. **Flat likelihood, moving forecast.** `sus_r2` and `sus_r3` are flat over the whole bound (0 to 1) and `sus_after_1` over 0.4 to 1.0. The VE moves by 25-33 points along them with the data fit unchanged (anchor 0.32-0.36 throughout).
2. **`sus_r3` has the largest range, `sus_after_1` and `sus_r2` follow.** Susceptibility at later infection orders matters for the booster because the booster acts on an older, more often reinfected population, and there are no data on it. This is the point for EDGE: part of the uncertainty is resolved by the India neonatal booster study (titers), but the impact is sensitive to protection at higher infection orders and ages, where we have no data.
3. **`p_symp_order2` is partly identified.** Four of seven values fit and the low end (0.0 to 0.5) is where the fit is good; high values raise VE to 91-98% at a cost of 2-3 log-lik.
4. **No single profile accounts for the full 39-point posterior spread** (the largest is 33), but `sus_r3` alone spans over 30 points, so the README's rule says that parameter alone drives much of the spread.
5. **Prediction check (README).** (1) Within 2 over at least 5 of 7 grid values for all four parameters: wrong for `p_symp_order2` (4 / 7), right for the other three; `sus_after_1` falling off below 0.25: right. (2) Refitted anchor within 0.355 +/- 0.07: right (0.32-0.36). (3) At least 10 points along `sus_r2` and `sus_after_1`: right; less along `sus_r3` and `p_symp_order2`: wrong (33 and 24 points), and the ordering of ranges (`sus_r2` > `sus_after_1` > `p_symp_order2` > `sus_r3`) is wrong, `sus_r3` is largest. (4) Each range below the 39-point posterior spread: right; any profile above 30 points: yes (`sus_r3`). (5) fast > slow > none at every grid point: right.

## Acceptance

Usable for the directional question and for the EDGE point: the India booster VE has a data-compatible range of roughly 50 to 85% under no decline, so a statement that a blind booster reaches 75% is conditional on unmeasured later-order protection. Not a posterior: grid values are conditional point refits (DE, 40 iterations, may be short of the optimum), one structure (infnum), one forecast seed per refit, take fixed at 0.6, and the range is a sensitivity range, not a probability interval. [Exp185](../185_ecuador_age_data_profile_scoring/README.md) uses rural-Ecuador age data to discriminate among these fits.

## Next

- [Done, see `../185_ecuador_age_data_profile_scoring/SUMMARY.md`]: score the 28 fits against Ecuador age-specific prevalence and refit.
- Repeat for Bangladesh and Malawi ([exp187](../187_bangladesh_profile_likelihood_booster_ve/SUMMARY.md), [exp188](../188_malawi_profile_likelihood_booster_ve/SUMMARY.md): done).

## Artifacts

`README.md` (design, predictions), `profile_fit.py` (refits), `run_forecast.py` (forecasts), `analyze.py`, `drive.sh`; `outputs/profile_fits.jsonl` (28 refits), `outputs/raw_profile.jsonl` (forecast records), `outputs/profile_table.csv`, `outputs/profile_summary.txt`, `outputs/map_start.json` (warm start); `figures/profiles.png`.
