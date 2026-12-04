# Exp 170 — Bangladesh and India booster headroom against the 75% VE goal: primary take and burden-decline sweeps

**Date:** run 2026-12-04 (local, 288 fits, 884 s); written 2026-12-04.

**Question.** Exp [167](../167_malawi_booster_take_headroom/SUMMARY.md), [168](../168_malawi_booster_headroom_slow_decline/SUMMARY.md) and [169](../169_malawi_maternal_take_sensitivity/SUMMARY.md) found that Malawi's headroom at the 0.6 pin is small and depends on the assumed burden decline. Do Bangladesh and India behave the same way? Design and a prediction were written in `README.md` before the run.

**Method.** Exp167/168's machinery for Bangladesh (13 fits in the fast and slow trajectories, 14 under no decline) and India (10 fits): actual ROTAC primary series, blind 9-month booster (take 0.85, coverage = MCV1) from 2035 or 2040, course take 0.7, 0.6, 0.5, 0.4, fast (-7.66%/yr, mode B), slow (-1.45%/yr, mode B) and no decline (`run.py`, `analyze.py`). Pins: Bangladesh 0.6; India 0.6 primary and 0.5 alongside. VE = 1 - incidence ratio to the unvaccinated run, masked below 5% of 2022 incidence.

**Result.** **The goal is reached at the 0.6 pin under the fast decline at both sites, and the decline matters at both: at Bangladesh a stalled or slow decline never reaches 75% at any take (median 57-64% at 0.6), while India reaches it at 0.6 only in 8 of 10 fits under slow decline and 6 of 10 (2 of 10 by 2045) under no decline, with the two Hasso `infnum` fits never getting there. India has clearly more headroom than Malawi, Bangladesh clearly less when the decline slows.**

![Bangladesh and India under-2 VE with a 2035 booster by primary course take under fast, slow and no decline](figures/headroom_by_site_scenario.png)

Under-2 VE with a 2035 booster, median over fits [min-max] (`outputs/headroom_table.csv`, `outputs/headroom_summary.txt`), primary-only VE in brackets:

| Site, decline | Take | 2036 | 2045 | Fits at or above 75% in 2045 | Fits ever | Median first year |
|---|---|---|---|---|---|---|
| Bangladesh fast | 0.7 | 81% [67-89] (P 45%) | 99% | 13 / 13 | 13 / 13 | 2036 |
| | **0.6** | **73% [60-83]** (P 37%) | 95% | 13 / 13 | 13 / 13 | 2037 |
| | 0.5 | 66% [51-76] (P 29%) | 89% | 13 / 13 | 13 / 13 | 2039 |
| | 0.4 | 59% [45-68] (P 22%) | 82% | 10 / 13 | 13 / 13 | 2043 |
| Bangladesh slow | 0.7 / **0.6** / 0.5 / 0.4 | 63 / **57** / 52 / 48% | 69 / **63** / 58 / 53% | 0 / 13 | 0 / 13 | never |
| Bangladesh none | 0.7 / **0.6** / 0.5 / 0.4 | 59 / **55** / 51 / 47% | 62 / **57** / 52 / 47% | 0 / 13, 1 / 14, 1 / 14, 0 / 14 | 0 / 13, 1 / 14, 1 / 14, 0 / 14 | one fit only |
| India fast | 0.7 | 94% [55-96] (P 65%) | 100% | 10 / 10 | 10 / 10 | 2035-2036 |
| | **0.6** | **89% [51-93]** (P 52%) | 100% | 10 / 10 | 10 / 10 | 2036 |
| | 0.5 | 82% [48-90] (P 41%) | 99% | 10 / 10 | 10 / 10 | 2036 |
| | 0.4 | 75% [46-85] (P 31%) | 95% | 9 / 10 | 10 / 10 | 2036-2037 |
| India slow | 0.7 | 85% [57-91] | 84% | 8 / 10 | 8 / 10 | 2036 |
| | **0.6** | **79% [54-86]** | 77% | 8 / 10 | 8 / 10 | 2036 |
| | 0.5 | 72% [51-80] | 70% | 1 / 10 | 3 / 10 | 2036 |
| | 0.4 | 65% [49-73] | 65% | 0 / 10 | 0 / 10 | never |
| India none | 0.7 | 82% [57-88] | 78% | 6 / 10 | 6 / 10 | 2036 |
| | **0.6** | **75% [53-82]** | 72% | 2 / 10 | 6 / 10 | 2036 |
| | 0.5 | 68% [50-75] | 65% | 0 / 10 | 0 / 10 | never |
| | 0.4 | 61% [47-68] | 60% | 0 / 10 | 0 / 10 | never |

A 2040 booster gives the same pattern shifted by five years (`outputs/headroom_summary.txt`): at 0.6 Bangladesh fast has 82% in 2041 and 100% in 2050, India fast 91% and 100%.

## Observations

1. **Fast decline: both sites clear the goal at the pin, later at Bangladesh.** At 0.6 a 2035 booster is at 89% in 2036 in India (8 of 10 fits at or above 75%, all 10 by 2037) and 73% in Bangladesh (6 of 13; median first year 2037). Bangladesh has less margin because its primary programme only began in 2028, so primary-only VE is 37% against 52% in 2036. The fast-decline curves are mostly the decline: primary-only VE reaches 47% (Bangladesh) and 66% (India) by 2045 at 0.6.
2. **Slow or no decline: Bangladesh never gets there.** At 0.6 the booster median is 57% (slow) and 55% (none) in 2036 and 63% and 57% in 2045. Even at take 0.7 the best fit stays below 75% under slow decline (73% in 2045). The one Bangladesh exception under no decline is the second Hasso `infnum` seed (78-81% at 0.6, 0.4-0.6 only; it is absent from the mode-B runs because exp139 stored a decay constant for the other seed only), so the 1 / 14 is a single fit, not a result.
3. **India under slow or no decline sits on the edge at 0.6, and the split is by structure.** At 0.6 the cohort `age_binned` fits are 79-86% (slow) and 71-82% (none) in 2036, the Hasso `age_binned` fits 70% (slow) and 67% (none), and the Hasso `infnum` fits 54-58% (slow) and 53-54% (none). Under slow decline 8 of 10 fits reach 75% (the cohort fits plus the Hasso `age_binned` pair in 2045), with no decline only the cohort fits at the top of their range (6 of 10 ever, 2 of 10 in 2045). The India result is therefore about the structure the Hasso data favour, as at Malawi (exp168 observation 3).
4. **The India pin matters: 0.5 loses the goal in most of the stalled-decline cases.** Under slow decline 8 of 10 fits are at or above 75% in 2045 at 0.6 and 1 of 10 at 0.5; with no decline it is 2 of 10 and 0 of 10. Under the fast decline the pin barely matters (10 of 10 at 0.5 and 0.6). If the real India take is nearer 0.5, the conclusion depends on the decline.
5. **Malawi is not unusual in depending on the decline, but sites differ in how much.** Fraction of fits ever at or above 75% at 0.6 (fast / slow / none): Malawi 10/10, 8/10, 0/10; India 10/10, 8/10, 6/10; Bangladesh 13/13, 0/13, 1/14 (single fit). Median booster VE in 2045 at 0.6 (fast / slow / none): Malawi 90 / 76 / 53%; India 100 / 77 / 72%; Bangladesh 95 / 63 / 57%.
6. **Prediction check.** Written beforehand: fast decline reaches 75% in or near the introduction year at both sites (partly wrong: India yes, Bangladesh median 2037 with 6 of 13 in the first year); Bangladesh does not reach it under slow decline at 0.6 or 0.5 (confirmed); India reaches it under slow decline at 0.6 (confirmed, and earlier than predicted, 2036 not late); Bangladesh never reaches it under no decline (confirmed apart from the single fit above); India reaches it under no decline only at 0.7 and not at 0.6 (wrong: the median is exactly 75% in 2036 and 6 of 10 fits ever reach it, because 6 of 10 fits are cohort fits that sit at the goal).

## Acceptance

Usable for the cross-site comparison the Malawi exp167/168 asked for. It supports the user's reading that boosters are very helpful everywhere (under the fast decline at 0.6 the 2036 booster VE is 36-37 points above primary-only VE at both sites; under no decline 28 points at Bangladesh and 36 at India) but not that they close the gap at every site under every decline: that depends on the assumed burden decline and, at India, on the pin and the symptom structure. Limits: no under-1 anchor check for these sites (Bangladesh has no 2022 programme, India's 2022 state is a coverage plateau, the anchors are trial or case-control designs at their own ages and coverage); fitted FOI taken to represent 2022, no decline before 2022, constant demography, no importation, VE includes herd effects; m = 0.43 fixed (exp169: insensitive when the course take is pinned, tested for Malawi only); booster take 0.85 and coverage MCV1 not varied (the user considers 0.85 at MCV1 coverage already optimistic); the Bangladesh and India structures are not separated by their cohort data; fits are not independent draws, and the mode-B Bangladesh Hasso `infnum` fit is one seed.

## Next

- Refit the Hasso `infnum` structures (Malawi, India, Bangladesh) with the VE anchor weighted, since they drive the shortfall at all three sites.
- Repeat the m check (exp169) at India, where the maternal duration is short (26-34 d), to confirm insensitivity there.
- Check whether the seroconversion trials' maternal-immunity mix matches the fitted maternal durations.

## Artifacts

`README.md` (design, prediction), `run.py` (fits; `SITES_RUN`, `TAKES`, `WORKERS` env), `analyze.py` (tables and figure), `outputs/raw_results.jsonl` (per-fit results), `outputs/run_exp170.log`, `outputs/headroom_table.csv`, `outputs/headroom_summary.txt`, `outputs/coverage_rotac_series.csv` and `outputs/forecast_scn_smooth_vx_free_cases.csv` (inputs copied from exp167); `figures/headroom_by_site_scenario.png`.
