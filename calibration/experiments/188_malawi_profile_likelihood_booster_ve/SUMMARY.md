# Exp 188 — Malawi profile likelihoods: among fits that fit the data the no-decline booster VE stays at 43-49%, so unlike India it does not depend on the unidentified natural-history parameters

**Date:** fits and forecasts run 2026-12-17 on zebra; written 2026-12-17.

**Question.** [Exp184](../184_india_profile_likelihood_booster_ve/SUMMARY.md) found India's booster VE moves 24-33 points along flat profiles. [Exp176](../176_cross_site_booster_synthesis/SUMMARY.md) argued Malawi's lower VE comes from the maternal-take assumption, not natural immunity. Does the Malawi booster VE depend on the same unidentified parameters?

**Result.** **No. Among the 9 refits within 2 log-lik of the best the 2036 booster VE with no decline is 43-49% (median 46%), with fast decline 61-66% and slow decline up to 57%; none reaches 75% (the highest point in any scenario within 2 log-lik is 66%). Fits reach 74% (no decline) or 88% (fast) only where `p_symp_order2` or `sus_r3` are pushed to extremes that cost 11-14 log-lik.**

![Profile log-likelihood and 2036 under-2 booster VE by decline scenario along four Malawi profiles](figures/profiles.png)

Exp174 Malawi wide fit as warm start, composite likelihood (Hasso case-age shape, ITS under-1 VE and Madhi anchors), course take 0.6, m = 0.43, 5 grid points per parameter, 20 refits, exp179 baseline forecast with a 2035 booster at take 0.85 (`outputs/analysis_summary.txt`, `outputs/profile_table.csv`; best joint log-lik -1454.40, equal to the exp174 fit):

| Profile | Within 2 of best | VE none (all 5 points) | VE none within 2 | VE fast within 2 |
|---|---|---|---|---|
| `p_symp_order2` | 4 / 5 | 45-74% | 45-46% | 65-66% |
| `sus_after_1` | 2 / 5 | 42-46% | 43-46% | 62-65% |
| `sus_r2` | 2 / 5 | 44-57% | 45-49% | 61-66% |
| `sus_r3` | 1 / 5 | 45-51% | 46% | 65% |

## Observations

1. **Insensitive where the likelihood is flat.** The booster VE is almost constant (43-49%) across the profile points that fit; the large VE values come from points that fit badly (`p_symp_order2` = 0: -13.9 log-lik, VE 74%; `sus_r3` at 0.5 to 1.0: -8 to -12 log-lik, VE up to 80% fast). This matches the exp176 argument that Malawi's ceiling is set by take and the maternal-take assumption: [exp179](../179_malawi_neonatal_dose/README.md) tests the neonatal dose.
2. **The anchors are not reached.** The ITS under-1 VE (band 0.25-0.47) is below 0.25 at 15 of 20 points (0.21-0.24 at the best points) as in exp172/174; the Madhi VE is 0.53-0.57.
3. **Data weaker than India's.** `sus_after_1`, `sus_r2` and `sus_r3` are better determined than in India (only 1 to 2 of 5 grid points within 2), because the likelihood includes two VE anchors and a case-age shape; the cohort data for India leave them flat.
4. **Maternal duration** along the best fits is 73-88 days (30-40 days at some `sus_r2` points).
5. **Prediction check (README).** (1) At least 4 of 5 within 2 for `sus_r2`, `sus_r3`, `p_symp_order2`: wrong for `sus_r2` (2 / 5) and `sus_r3` (1 / 5), right for `p_symp_order2` (4 / 5); `sus_after_1` the best determined: wrong (2 / 5, `p_symp_order2` is best). (2) ITS below 0.25-0.47 at at least 80% of points: close (75%). (3) VE none varies by 10-20 points along each profile: within the supported points it varies by 1-4 points (wrong, narrower); over all 5 points the ranges are 4 (`sus_after_1`), 6 (`sus_r3`), 13 (`sus_r2`) and 29 (`p_symp_order2`). (4) Median VE none below 60% and no point at 75%: right (median 46%, maximum 74%); between 20% and 80% of points reach 75% under fast decline: wrong (3 of 20 = 15%).

## Acceptance

Usable for the directional question: the Malawi answer (a blind booster does not reach 75% without decline) holds across the data-compatible natural-history parameters, so for Malawi the risk is the maternal and take assumptions rather than natural immunity. Limits: 5 of 7 grid points, 30 DE iterations at about 14 s per evaluation (some refits may be short of the optimum, particularly the high-`sus_r3` points), one structure (infnum), one warm start, one forecast seed, m fixed at 0.43, "fast" decline is the site rate -4.29%/yr, hospital case-age data and two VE anchors constrain Malawi much less directly than a birth cohort.

## Next

- Vary maternal duration and the maternal-take factor along the same profiles (exp179 shows the neonatal dose adds about 10 points).
- Mid-decline forecasts for Malawi.

## Artifacts

`README.md`, `profile_fit.py`, `run_forecast.py`, `analyze.py`, `drive.sh`; `outputs/profile_fits.jsonl`, `outputs/raw_profile.jsonl`, `outputs/profile_table.csv`, `outputs/analysis_summary.txt`; `figures/profiles.png`.
