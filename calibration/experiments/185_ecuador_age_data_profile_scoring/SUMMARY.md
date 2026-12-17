# Exp 185 — Rural-Ecuador age data rule out the corner fits but leave the India booster VE range wide (52-85% with no decline)

**Date:** stage 1 run 2026-12-16 (local); stage 2 refits run 2026-12-16 to 17 on zebra; written 2026-12-17.

**Question.** [Exp184](../184_india_profile_likelihood_booster_ve/SUMMARY.md) showed the India cohort likelihood is flat along `sus_after_1`, `sus_r2`, `sus_r3` and `p_symp_order2` while the 2036 booster VE moves 24-33 points. AK's rural-Ecuador case-control data (EIA, pre-vaccine cycles, weighted prevalences by age group <1, 1-4 and 5+) give symptomatic and asymptomatic rotavirus prevalence including age 5+, which the cohorts do not see. Do they discriminate among the fits, and what happens to the booster VE range among the fits they support? (Data tables are in the README.)

**Result.** **They discriminate strongly (Ecuador-term log-lik from -3.6 to -249 across the 28 fits), mainly by rejecting `sus_r2 = 0`, `sus_r3 = 0` and high `p_symp_order3plus`, and by favouring `p_symp_order3plus` of 0.04-0.07. But among the 15 refits within 4 log-lik of the best the 2036 booster VE with no decline still spans 52-85% (median 64%) and 4 of 15 reach 75%; within 2 log-lik (11 fits) it spans 52-83% with 2 of 11 at 75% or above. The data move the median and the share above 75% down but do not narrow the range.**

![Stage 1: Ecuador-term log-lik against 2036 booster VE, and the symptomatic share at age 5+ by fit](figures/stage1_scoring.png)

![Stage 2: combined log-lik (cohort plus Ecuador) of the 20 refits against 2036 booster VE with no decline, and against p_symp_order3plus](figures/stage2_profiles.png)

**Stage 1 (score the 28 exp184 fits, no refit; `outputs/stage1_summary.txt`).** Fits within 4 log-lik of the best (n = 9): VE none 53-76% (median 61%), against 48-92% (median 62%) over all 28; only 1 of 9 reaches 75%. Best-supported fits have `p_symp_order3plus` 0.02-0.03. The model's infant-to-5+ ratio of infection prevalence is median 1.65 against 3.2 in the data (flatter than observed). Assuming the EIA detects only half or a quarter of asymptomatic infections gives within-4 VE none 51-76% and 51-68% (median 59-60%).

**Stage 2 (20 refits with the Ecuador terms, `outputs/stage2_summary.txt`, `outputs/stage2_table.csv`).** Grid points 0, 1, 3, 5, 6 of each profile; the other 11 parameters plus an Ecuador transmission rescale refitted (DE warm start, 25 iterations); best total log-lik -276.5 (cohort -274.7, Ecuador -1.8).

| Subset (combined log-lik) | n | VE none | VE slow | VE fast | at or above 75% (none / slow) |
|---|---|---|---|---|---|
| within 2 of best | 11 | 52-83% (median 62%) | 54-87% | 63-97% | 2 / 2 |
| within 4 of best | 15 | 52-85% (median 64%) | 54-89% | 63-97% | 4 / 4 |
| all 20 refits | 20 | 52-93% (median 65%) | | | |

## Observations

1. **Rejected corners.** `sus_r2 = 0` and `sus_r3 = 0` cost 92 and 72 log-lik (they put the symptomatic share at 5+ at 0.7 and 0.96); `p_symp_order2 = 0` costs 9. Susceptibility at later orders cannot be zero, which the cohorts alone allowed.
2. **After refitting, the Ecuador terms cost 1.6-4.5 log-lik at the supported points.** The fit can reproduce the 5+ prevalence and the symptomatic share (4.8% in the data) with a low later-order symptom probability, so the cohort and Ecuador data are compatible at `p_symp_order3plus` 0.04-0.07.
3. **The booster VE range does not narrow.** The 52-85% range under no decline remains. The medians are 62-65% (with and without the data), against 75% for the India point fits in [exp176](../176_cross_site_booster_synthesis/SUMMARY.md).
4. **The share of data-compatible refits above 75% under no decline is 18% (2 of 11) to 27% (4 of 15).** Under fast decline most data-compatible fits are above 75% (63-97%).
5. **Weak points of the data.** Infant and toddler asymptomatic prevalence rests on 2 and 4 positives; the 5+ control prevalence (25 positives, 3.6%) and the case RV-diarrhea prevalence carry the information. EIA is less sensitive than the PCR used in MAL-ED and the stage 2 refits assume sensitivity 1 (sensitivity was varied in stage 1 only).
6. **Prediction check (README).** (1) Best and worst differ by more than 4 log-lik on the Ecuador terms: right. (2) At least 20 of 28 fits above a 15% symptomatic share at 5+: wrong (the median model share is 4.9%, data 4.8%). (3) Lowest `p_symp_order3plus` fits score best on 5+: right; `p_symp_order2` profile VE range narrows by less than 5 points: not tested cleanly in stage 2. (4) Range narrower than 25 points within 2 log-lik: wrong (31 points in stage 2, 23 in stage 1 within 4). (5) Model infant to 5+ ratio above the data's in at least 20 of 28: wrong (1.65 against 3.2, the model is flatter).

## Acceptance

Usable as a check on exp184: the Ecuador age data remove implausible corner fits and keep a data-compatible range of roughly 50-85% under no decline with a median near 62-64%. It supports the statement that a blind booster reaches 75% in some but not most data-compatible India fits under no decline, and in most under fast decline. Not a posterior; transfer of natural-history parameters from Ecuador to India is assumed (transmission level free); EIA sensitivity unmodeled in stage 2; model has no age classes between 3 and adult; cases were pooled across cycles without per-cycle denominators so only population prevalences are scored.

## Next

- Rerun stage 2 with a lower assumed EIA sensitivity for asymptomatic detection, or with age classes beyond 3 years.
- Longer birth cohorts (3 to 5 years) would identify later-order parameters directly.

## Artifacts

`README.md` (data tables, design, predictions, caveats), `stage1.py` (scoring, env `ASYM_SENS`), `profile_fit_ecu.py` and `run_forecast_ecu.py` (stage 2), `analyze_stage2.py`, `drive.sh` and `drive2.sh`; `outputs/stage1_scores*.csv`, `outputs/stage1_merged.csv`, `outputs/stage1_summary.txt`, `outputs/profile_fits_ecu.jsonl`, `outputs/raw_profile_ecu.jsonl`, `outputs/stage2_table.csv`, `outputs/stage2_summary.txt`; `figures/stage1_scoring.png`, `figures/stage2_profiles.png`. The `.csv` data tables in `data/` are git-ignored; the same tables are in the README.
