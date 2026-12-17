# Exp 179 — Malawi neonatal dose: an extra dose adds about 10 points to the booster VE, the neonatal timing adds almost nothing, and no-decline Malawi still does not reach 75%

**Date:** runs 2026-12-14 (zebra); SUMMARY written 2026-12-16; `analyze.py` figure added at close.

**Question.** Would a first dose in the first week of life, with or without the 2035 blind 9-month booster, raise Malawi's under-2 symptomatic VE, under the model's maternal rule (take in maternally immune infants = m x take, m = 0.43, with m = 1 as sensitivity)? ([Exp176](../176_cross_site_booster_synthesis/SUMMARY.md) found that Malawi's low ceiling is the maternal-take assumption.) Design and predictions: `README.md`.

**Method.** Exp176's Malawi fits (10) and machinery, actual ROTAC rollout, booster take 0.85, coverage 0.89, 2022-2050, burden decline fast (-4.29%/yr, mode B) and none, booster in 2035 at 9 months (and at 6 months in a second run). Schedules (days of age): **S0** 42, 70 (current); **S1** 5, 42, 70; **S2** 5, 56, 98; **S3** 42, 70, 98 (control, added after the main runs: an extra dose with no neonatal timing). Two ways to set take: **pin A** per-dose take fixed at the value that gives course take 0.6 for S0 (an extra dose adds take), **pin B** each schedule re-pinned to course take 0.6 (timing only). m in {0.43, 1}.

**Result.** **Adding a dose raises the 2036 booster VE by about 10 points (S1, pin A, m = 0.43: 64% against 54% under no decline, 81% against 72% under fast decline) and the primary-only VE by 13 to 15; the neonatal timing alone (pin B) changes it by at most 1.4 points. A control dose at 14 weeks instead of at birth (S3) does as well or better (67% and 86%), so the gain comes from the extra dose, not from giving it at birth. Under no decline no schedule brings the median to 75% (S1 pin A 64% [49-76], S3 67% [56-81]), although 2 of 10 fits reach it. Under fast decline the 2035 booster is at or above 75% from the first year in all 10 fits for S1 pin A, S2 pin A and S3 (S0: median first year 2038.5).**

![2036 under-2 VE, primary only (light) and with the 2035 9-month booster (dark), by schedule and pin, no decline and fast decline, m = 0.43 and m = 1 (median, min-max over 10 fits)](figures/neonatal_dose.png)

2036 under-2 VE with a 2035 9-month booster, median [min-max] over 10 fits (primary only in brackets); `outputs/neonatal_table.csv`, `outputs/neonatal_summary.txt`:

| Schedule, pin | m | Fast decline | No decline | Fits ever at or above 75% (none) |
|---|---|---|---|---|
| S0 (42, 70), course take 0.6 | 0.43 | 72% [61-85] (44%) | 54% [42-63] (37%) | 0 / 10 |
| | 1 | 72% [62-86] (41%) | 55% [42-64] (36%) | 0 / 10 |
| S1 (5, 42, 70), pin A | 0.43 | 81% [69-96] (59%) | 64% [49-76] (50%) | 2 / 10 |
| | 1 | 82% [74-98] (59%) | 67% [53-80] (51%) | 2 / 10 |
| S1, pin B | 0.43 | 72% [63-86] (46%) | 55% [43-65] (39%) | 0 / 10 |
| | 1 | 73% [64-88] (44%) | 57% [43-66] (38%) | 0 / 10 |
| S2 (5, 56, 98), pin A | 0.43 | 84% [72-98] (63%) | 66% [51-78] (51%) | 2 / 10 |
| | 1 | 82% [74-98] (59%) | 66% [53-79] (51%) | 2 / 10 |
| S2, pin B | 0.43 | 71% [61-83] (43%) | 53% [42-62] (36%) | 0 / 10 |
| S3 (42, 70, 98), pin A | 0.43 | 86% [76-99] (66%) | 67% [56-81] (53%) | 2 / 10 |
| | 1 | 82% [74-98] (59%) | 66% [54-78] (50%) | 2 / 10 |

S0 under no decline and m = 0.43 reproduces the exp176 median of 54%. 2045 booster VE: S1 pin A 98% (fast) and 64% (none) against 90% and 53% for S0.

## Observations

1. **The gain is an extra dose.** Pin A adds +9 to +12 points to the booster VE under both declines (S0 to S1: +9 fast, +11 none at m = 0.43; +11 and +12 at m = 1) and +13 to +15 to the primary-only VE. Re-pinning to the same course take (pin B) leaves it within 1.4 points (S1: +0.8 fast, +1.4 none at m = 0.43; S2: -0.5 and -1.0).
2. **Timing at birth does not help.** The dose at 5 days meets the lowest take (m x take), and under pin B the per-dose take is raised to keep the course take at 0.6, so the schedule gains nothing. The S3 control, three doses at 6, 10 and 14 weeks, gives 86% (fast) and 67% (none) at m = 0.43 against S1's 81% and 64%, and 82% and 66% against 82% and 67% at m = 1.
3. **m matters little for the schedule gain.** S1 pin A adds +9 to +11 at m = 0.43 and +11 to +12 at m = 1; the absolute level under no decline rises only by 1 to 3 points with m = 1 (S0 54% to 55%, S1 64% to 67%). The large m effect in exp176 was measured at per-dose take 1; at the 0.6 pin used here it is small.
4. **The 75% question.** Under no decline no schedule reaches 75% at the median; 2 of 10 fits do (at or above 75% from 2035 on). Under fast decline the primary-only VE of S1 pin A and S2 pin A passes 75% by 2043-2045 in 8 of 10 fits, against 4 of 10 for S0 at 2050.
5. **6-month booster.** Moving the booster to 6 months changes the 2036 booster VE by -1 to -1.3 points under fast decline at m = 0.43 and by +2.0 to +2.5 under no decline; at m = 1 the change is +1.6 to +2.0 (fast) and +5.6 to +6.9 (none). So the gain is larger under no decline and at m = 1, not at m = 0.43 as predicted, and it is slightly negative under fast decline at m = 0.43 (S0 71.6% to 70.6%).
6. **Prediction check (README).** Pin B within 3 points of S0 at m = 0.43: right (+0.8 to +1.4 S1, -0.5 to -1.0 S2); at m = 1 positive 0 to 4: right (S1 +1.3 fast and +1.6 none; S2 +1.2 and +0.7, booster VE). Extra dose (pin A) raises primary-only by 4 to 10 and with-booster by 2 to 6 at m = 0.43: wrong, larger (+13 to +15 and +9 to +11), S2 similar to S1: right, slightly larger. No scenario reaches 75% under no decline at m = 0.43: right at the median, but 2 of 10 fits do. Under fast decline S1 and S2 reach 75% earlier than S0 (S0 first year 2038.5): right (2035). At m = 1 S1 and S2 add less than at m = 0.43: wrong (about equal or slightly more). Pin B moving VE by more than 5: not triggered. 6-month adds 1 to 4 points: mixed (see 5); wrong if above 6 or negative: both occur (S0 m = 1 none +6.9, S0 fast m = 0.43 -1.0). S3 within 3 points of S1: right at m = 1 (fast 82.3 against 82.4; none 66.0 against 67.3); at m = 0.43 S3 is 3.0 (none) and 5.4 (fast) above S1, so the gain is the extra dose and S1 does not beat S3.

## Acceptance

Usable for the directional claim that a neonatal dose helps in Malawi only because it is an additional dose with the same per-dose take (about +10 points under no decline); it is not evidence that early timing or a neonatal vaccine works better. Not usable as a forecast of an RV3-BB-like vaccine: the model gives every dose the same per-dose take, does not distinguish a strain with different interference, and the maternal rule is the single ROTAHOST ratio. Further limits: primary-series VE and take not refit for the new schedules, coverage assumed to follow ROTAC with no extra birth-dose coverage, the 10 fits are the exp176 Malawi fits (not the exp172 Hasso refits), and the fast-decline `k` is fitted per fit with its known sensitivity (exp174-175).

## Next

- A neonatal-specific take (higher or lower than the later doses) would show whether a different vaccine could do more than an extra dose; pin A gives the neonatal dose the same per-dose take as later doses, so the next run should state the neonatal per-dose take explicitly.
- Booster timing on its own (6 against 9 months) at the other sites is in [exp186](../186_india_6month_booster/README.md) (India only).

## Artifacts

`README.md` (design, predictions, two addenda), `run.py` (runner; env `SCHED`, `PIN`, `BTIME`, `MFIX`), `analyze.py`, `drive.sh`, `drive6.sh`, `drive_s3.sh` (orchestration), the raw forecast records in `outputs/` named raw_<schedule>_<pin>_m<m> (S0-S3, with a _6mo variant), `outputs/neonatal_table.csv`, `outputs/neonatal_summary.txt`, `outputs/neonatal_ve_by_fit.csv`, run logs; `figures/neonatal_dose.png`.
