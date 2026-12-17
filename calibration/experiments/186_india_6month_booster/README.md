# Exp 186 — India: 6-month against 9-month booster on the exp181 posterior draws

**Date:** 2026-12-16 (written before any run).

**Question.** Every India booster forecast so far ([exp176](../176_cross_site_booster_synthesis/SUMMARY.md), [exp181](../181_india_posterior_booster_forecast/README.md)) uses a 9-month booster. [Exp179](../179_malawi_neonatal_dose/README.md) tested a 6-month booster for Malawi only (gain -1 to +2 points at m = 0.43, up to +7 at m = 1 under no decline). The IPM cohort model reports greater impact for a 6-month strategy. For India, does a 6-month booster raise the 2036 under-2 VE over a 9-month one, and does it change the share of posterior draws at or above 75%? And what does a moderate decline (-4.3%/yr, "mid") look like, which exp181 did not run?

**Design.** The same 60 posterior draws as exp181 (`../181_india_posterior_booster_forecast/outputs/draws_flat.json`; the exp180 chains behind them were the unconverged 3000-step ones), same machinery (exp177 `run.py`, text-patched so the layout is `BTIME`), course take 0.6, booster take 0.85, m = 0.43, 2035 booster, fast / mid / slow / none decline. `BTIME=6mo` for all four; `BTIME=9mo` for `mid` only (the other three are exp181's 9-month records). `run_forecast.py`; `outputs/raw_{BTIME}.jsonl`.

**Predictions (before running).**
1. The 6-month median 2036 booster VE is within 4 points of the 9-month median for every decline scenario (the Malawi gain at m = 0.43 was -1 to +2).
2. Under slow and no decline the 6-month gain is positive, 1 to 5 points at the median.
3. The share of draws at or above 75% changes by less than 10 percentage points between the 6- and 9-month schedules.
4. Under mid decline the 9-month median VE lies between the fast (89%) and slow (78%) medians, and at least 75% of the draws are at or above 75%.

**Caveats.** Draws are from unconverged chains (exp180), and the Ecuador age data (exp185 stage 1) remove the high-VE tail, so absolute shares are optimistic; the comparison between schedules is within the same draws. Maternal take factor fixed at 0.43. Course take pinned, not drawn.
