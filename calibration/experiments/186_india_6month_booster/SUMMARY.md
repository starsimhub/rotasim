# Exp 186 — India: a 6-month booster adds under one point over a 9-month booster, and a moderate decline puts 87% of draws above 75%

**Date:** run 2026-12-16 on zebra; written 2026-12-17.

**Question.** All India booster forecasts so far use a 9-month booster. Does a 6-month booster raise 2036 under-2 VE over a 9-month one, and does it change the share of posterior draws at or above 75%? What does a moderate decline (-4.3%/yr, "mid"), not run in [exp181](../181_india_posterior_booster_forecast/README.md), look like?

**Result.** **A 6-month booster adds 0.1 to 0.9 points at the median (fast 0.1, mid 0.4, slow 0.7, none 0.9) and moves the share of draws at or above 75% by at most 3 points (mid 87% to 90%, slow 68% to 70%, none 47% to 50%). Under mid decline the median 9-month VE is 84% (5-95%: 70-96%) and 87% of draws are at or above 75%.**

![6-month against 9-month booster 2036 under-2 VE for 60 India posterior draws, by decline scenario](figures/six_vs_nine.png)

Same 60 draws as exp181 (unconverged exp180 chains), course take 0.6, booster take 0.85, m = 0.43, 2035 booster (`outputs/summary_6v9.txt`, `outputs/ve_by_draw.csv`):

| Decline | 9-month median | 6-month median | Share at or above 75% (9 / 6 month) | Primary-only median | Increment from booster (mean, 9 month) |
|---|---|---|---|---|---|
| Fast | 89.5% | 89.8% | 97% / 97% | 66.8% | 24 points |
| Mid | 83.9% | 84.4% | 87% / 90% | 54.5% | 31 points |
| Slow | 78.3% | 78.5% | 68% / 70% | 45.4% | 34 points |
| None | 74.7% | 75.0% | 47% / 50% | 41.3% | 33 points |

## Observations

1. **Timing does not matter much for India.** The gain is below 1 point everywhere; it grows as the decline slows (more transmission, so the earlier booster acts on more infants who would be infected between 6 and 9 months).
2. **The booster increment is 31 to 34 points at the median under mid, slow and none, not 36-37** (exp176 point fits) because the draws have a higher primary-only VE.
3. **Mid decline.** Between the fast and slow medians as expected, with 87% of draws at or above 75% (6-month 90%).
4. **Prediction check (README).** (1) 6-month within 4 points of 9-month everywhere: right. (2) Positive 1-5 point gain under slow and none: half right (positive but 0.7 and 0.9, below 1). (3) Share changes by under 10 percentage points: right. (4) Mid 9-month median between fast (89%) and slow (78%) and at least 75% of draws at or above 75%: right (84%, 87%).

## Acceptance

Usable for the schedule question for India (no meaningful gain from 6 months). The absolute shares are optimistic: the draws come from unconverged chains and [exp185](../185_ecuador_age_data_profile_scoring/SUMMARY.md) shows the Ecuador data remove part of the high-VE tail (within-4 median no decline 64%). Maternal take factor fixed at 0.43 and course take pinned.

## Next

- Run mid decline for Bangladesh and Malawi (not done).
- Malawi 6-month booster was tested in [exp179](../179_malawi_neonatal_dose/README.md).

## Artifacts

`README.md`, `run_forecast.py` (text-patched exp177 `run.py`, `BTIME` env), `analyze.py`; `outputs/raw_6mo.jsonl`, `outputs/raw_9mo.jsonl` (mid only), `outputs/ve_by_draw.csv`, `outputs/summary_6v9.txt`, run logs; `figures/six_vs_nine.png`.
