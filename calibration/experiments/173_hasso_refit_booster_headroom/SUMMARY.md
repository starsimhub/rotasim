# Exp 173 — Booster headroom with the refitted Hasso `infnum` fits (exp172), three sites

**Date:** run 2026-12-11 (local, 18 fits, 132 s); written 2026-12-11. Design and prediction: `README.md`, written before the run.

**Question.** [Exp172](../172_hasso_infnum_anchor_refit/SUMMARY.md) found that bringing the Hasso `infnum` fits into their VE anchor bands at the 0.6 pin costs 7 to 28 log-lik of case-age fit. Do the anchored refits change the booster headroom conclusions of [exp167](../167_malawi_booster_take_headroom/SUMMARY.md), [exp168](../168_malawi_booster_headroom_slow_decline/SUMMARY.md) and [exp170](../170_bgd_india_booster_take_decline_sweeps/SUMMARY.md)?

**Method.** Exp170's machinery (`run.py`) with the six exp172 fits (Malawi, India, Bangladesh; wide and tight) at course take 0.6, under fast, slow and no decline, with the per-fit mode-B decay constant fitted by the exp149 procedure (the Bangladesh `hasso_shape|infnum` constant reproduces exp149's, 0.0387 against 0.0375). Compared with the fits they replace, from the existing raw files (`analyze.py`): Malawi `hasso_its|infnum` (exp127 ITS-anchored), India and Bangladesh `hasso_shape|infnum` (exp124, no VE anchor). One fit per cell.

**Result.** **The refits move the pessimistic fits up only under the fast decline and where the anchor is actually met; under slow or no decline the conclusions stand. India's refits reach 75% under fast decline (2036-2037, against 2039 or never) but stay at 54-55% under slow decline and 46-48% with none; Malawi's ITS-in-band fit (tight) reaches 75% in 2039 under fast decline but not under slow decline (64% in 2036, 69% in 2045); only Bangladesh tight reaches 75% under slow decline (2041), and it does so with a 296-day maternal duration.**

![Booster VE for the exp172 refits and the fits they replace, three sites by three decline trajectories](figures/refit_headroom.png)

Under-2 VE with a 2035 booster at course take 0.6, primary-only to booster, one fit per row (`outputs/refit_headroom_table.csv`, `outputs/refit_headroom_summary.txt`):

| Site, decline | Replaced fit(s), 2036 | Refit wide, 2036 | Refit tight, 2036 | Refit tight, 2045 | First year at or above 75% (replaced / wide / tight) |
|---|---|---|---|---|---|
| Malawi, fast | 62 / 61% | 64% | 70% | 85% | 2044-2045 / 2042 / 2039 |
| Malawi, slow | 52 / 51% | 56% | 64% | 69% | never / never / never |
| Malawi, none | 43 / 42% | 46% | 53% | 53% | never |
| India, fast | 51 / 71% | 74% | 76% | 100% | 2045 and 2039 / 2037 / 2036 |
| India, slow | 54 / 58% | 55% | 54% | 59% | never |
| India, none | 53 / 54% | 48% | 46% | 46% | never |
| Bangladesh, fast | 60% | 67% | 83% | 100% | 2042 / 2039 / 2035 |
| Bangladesh, slow | 52% | 56% | 70% | 82% | never / never / 2041 |
| Bangladesh, none | 46% (and 78% for the second seed) | 50% | 57% | 59% | never |

Malawi under-1 VE in 2022: replaced fits 0.208 and 0.215; wide 0.238; tight 0.351 (inside the ITS band 0.25-0.47).

## Observations

1. **Malawi: reaching the ITS band raises VE by 6-10 points, not enough to change the slow-decline result.** The tight fit (under-1 VE 0.351, cost 7.1 log-lik in exp172) has 70% booster VE in 2036 under fast decline and reaches 75% in 2039, in line with the other Malawi fits (72% median, 2038-2039 at 0.6, exp167). Under slow decline it is at 64% in 2036 and 69% in 2045 and never reaches the goal, whereas the Malawi `age_binned` and cohort fits do (exp168).
2. **India: anchoring helps only in the fast case.** Fast decline: the replaced pair reached 75% in 2045 and 2039; the wide and tight refits reach it in 2037 and 2036, because primary-only VE in 2045 is 63-69% against 32-42%. Slow and no decline: the refits stay at 54-55% and 46-48% in 2036, as the shape-only fits (54-58% and 53-54%), so the exp170 India result (8 of 10 fits at 0.6 under slow decline) still rests on the cohort and Hasso `age_binned` fits, not on `infnum`.
3. **Bangladesh tight is the only fit that reaches the goal under slow decline, and its parameters are not credible.** Primary-only VE in 2036 is 60% against 26% for the wide fit, with the 296-day maternal duration and per-dose take 0.83 that bought the PROVIDE Year 1 target (exp172 observation 3). Under no decline it stays at 57%.
4. **The wide refits, which cost under 1 log-lik at Malawi and Bangladesh, change little.** Malawi wide is 2-4 points higher than the replaced fits throughout; Bangladesh wide 4-7 points higher; neither reaches 75% under slow or no decline.
5. **The decline matters more than the refit.** Across all six refits and three sites, under no decline the 2045 booster VE is at most 59%; under slow decline at most 82% (Bangladesh tight) and otherwise at most 69%.
6. **Prediction check.** Written beforehand: Malawi tight moves toward the other fits under fast decline (confirmed: 2039) and reaches 75% under slow decline (wrong: never); Malawi wide barely changes (confirmed); India refits move up toward the cohort fits (true for fast decline only; slow and no decline are unchanged or lower); Bangladesh wide near the shape-only fit (confirmed, a few points higher); Bangladesh tight reaches 75% in 2036 under fast decline (confirmed: 83% in 2036, first 2035) but stays below under slow decline (wrong: reaches it in 2041).

## Acceptance

Usable for the question asked: the exp167/168/170 conclusions about the Hasso `infnum` fits do not come from the search or from the anchor being left out. Anchoring them moves booster VE up by single digits to about 10 points at Malawi, up substantially at India under fast decline only, and up substantially at Bangladesh only by accepting a 296-day maternal duration. Under slow or no decline none of the Malawi or India refits reaches 75%. Limits: one fit per cell, no spread; the refits are single-seed point fits with four of the six at the widened `base_beta` cap (exp172); anchors differ by site and the Madhi and PROVIDE anchors are severity-specific; the Malawi comparison is exp127 (ITS only) against exp165-style (Madhi plus ITS) refits, so part of the Malawi change may be the added Madhi anchor; fitted FOI taken to represent 2022; no importation; VE includes herd effects; booster take 0.85 and coverage not varied; one course take (0.6), with the refits themselves fitted at 0.6, so India at 0.5 is not covered.

## Next

- Rerun the capped refits with `base_beta` up to 30, to see whether the cap limits the results (exp172 next step).
- Compute the India Hasso shape-only fit's Tamil Nadu VE at take 0.6, to separate the change due to the anchor from the change due to the new maternal duration.
- With the exp167-173 results, update the cross-site headroom picture: which assumptions (decline, take pin, structure) decide whether 75% is reached.

## Artifacts

`README.md` (design, prediction), `run.py` (forecast runs; mode-B decay constants fitted inside), `analyze.py` (tables and figure), `outputs/raw_results.jsonl`, `outputs/run_exp173.log`, `outputs/refit_headroom_table.csv`, `outputs/refit_headroom_summary.txt`, `outputs/coverage_rotac_series.csv` and `outputs/forecast_scn_smooth_vx_free_cases.csv` (inputs copied from exp170); `figures/refit_headroom.png`.
