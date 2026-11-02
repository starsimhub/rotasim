# Exp 115 — Malawi population impact and booster on the converged ridges at m = 0.70

**Date:** 2026-11-02.

**Question.** [Exp113](../113_malawi_order2_profile_m070/SUMMARY.md) showed the order-2 profile and VE fits are insensitive to `m` (0.43 vs 0.70) but that the per-dose take p_U falls (≈ 0.50 vs 0.73). Exp104 showed `m` matters downstream through the take cap. What do the exp111 Malawi impact and booster numbers become on the `m = 0.70` ridges?

**Method.** [Exp111](../111_malawi_impact_converged_ridges/SUMMARY.md) repeated with `m = 0.70` in the population model (`pop_model_hist`, p_M = 0.70 · p_U, per-dose p_U re-solved so the course take is unchanged) on the 15 exp113 `ve`-mode ridges (5 fixed order-2 multipliers × 3 seeds; `run.py`, 2,700 runs on zebra, 74 s). Same grid as exp111 (take sweep 0.40–0.98, coverage 0.40 / 0.664 / 0.85 / 0.89, FOI ×1 / ×0.85 / ×0.7;
booster take 0.85, 6 or 9 months, coverage rules `primcov`, `blind`, `anydose`, `series` at MCV1 0.89). The booster take multiplier in maternally protected infants is also `m` × 0.85.

**Result.** At the headline course take (0.6) the Malawi VE is the same as at `m = 0.43`; what changes is how high the course take can go. The feasible maximum swept take rises from 0.70–0.75 (exp111) to 0.90, so the best no-booster case (coverage 0.89, FOI ×0.7, take 0.90) is 62–65% <2y symptomatic VE at multipliers 0.75–1.0 (43–50% at `m = 0.43`), reaching 75% only at multiplier ≤ 0.25 (75.4% at 0.25, take 0.9, FOI ×0.7; 80%+ at 0).
At the data-favoured multipliers (0.75–1.0), the 75% target is still not reached. Booster increments are about 1 point larger than at `m = 0.43`.

![Malawi <2y symptomatic VE vs course take by multiplier (no booster, m = 0.70); booster VE by coverage rule at primary 0.664 (symptomatic <2y and all-infection 6-23m)](figures/malawi_m070_ridges.png)

## Observations

1. **Same VE at take 0.6.** <2y symptomatic VE, take 0.6, coverage 0.89, FOI ×1, multiplier 0 / 0.25 / 0.5 / 0.75 / 1.0: 54.1 / 45.1 / 39.4 / 35.9 / 33.5 at `m = 0.70`, against 53.9 / 45.3 / 39.7 / 36.2 / 34.0 at `m = 0.43` (differences ≤ 0.5 points). Coverage 0.664: 44.2 / 36.6 / 31.9 / 29.0 / 27.0. Consistent with exp104 obs. 1 (VE depends on the course take, not `m`).
2. **The take cap moves from ~0.75 to 0.90.** All 15 ridges reach 0.90 and none reach 0.95 or 0.98 (exp104 predicted a cap of about 0.90 at `m = 0.70`). The grid step is 0.05, so the cap is known only to that resolution.
3. **VE at the cap, coverage 0.89 (FOI ×1 / ×0.7), no booster.** Multiplier 0: 82.9 / 84.8; 0.25: 73.7 / 75.4; 0.5: 67.4 / 68.9; 0.75: 63.6 / 65.1; 1.0: 60.9 / 62.4. Smallest swept take reaching 75%: multiplier 0, take 0.85 (FOI ×1) or 0.80 (×0.7); multiplier 0.25, take 0.90 at FOI ×0.7 only; none at 0.5–1.0.
   The multipliers favoured by exp110/113 (0.75–1.0) therefore cap at about 61–65% even at a course take of 0.90.
4. **Course take 0.90 is not evidence; it is a ceiling.** The 0.6 headline is an assumption (exp101: VE fits pin only the take–VE relation); this experiment says what is achievable if take were higher, not what it is.
5. **Booster at primary 0.664 (9 mo, take 0.85), multipliers 0.75–1.0.** 6-23m all-infection increments: `series` +16.3–16.4, `any dose` +20.3–20.4, `blind` +25.4, `primcov` +19.0 (exp111 at `m = 0.43`: +15.5, +19.4, +24.4, +18.2). <2y symptomatic VE: no booster 27.0–29.0%, `series` 37.7–39.7, `any dose` 41.1–43.1, `blind` 46.5–48.6. At primary 0.89 (`blind` = `primcov`): 33.5–35.9% → 51.6–54.1 (`blind`), 49.9–52.3 (`any dose`), 48.6–51.0 (`series`).
6. **Rule ordering unchanged.** `blind` − `series` ≈ 9 points of 6-23m all-infection VE at primary 0.664; 6-month booster 2–3 points above 9 months in this grid, e.g. `series` +18.7 vs +16.4 at multiplier 0.75 (the gap is larger than at `m = 0.43`; not investigated).
7. **The no-booster 6-23m all-infection VE is lower** at `m = 0.70` (20.7–20.8% against 21.5–21.7% at primary 0.664 for multipliers 0.5–1.0), consistent with the lower p_U; the booster increment compensates partly.

## Acceptance

Usable as the Malawi impact and booster bracket for the infnum+age structure at `m = 0.70`, alongside exp111 at `m = 0.43`: report both, since `m` is an unanchored proxy. The qualitative conclusions are unchanged (75% is out of reach for the data-favoured multipliers; the booster adds 16–25 points of 6-23m all-infection VE depending on the coverage rule), and the take-cap-limited headline numbers move
substantially (best case 43–50% → 61–65%). Conditional on: multiplier at the 1.0 upper bound (exp110/113), `base_beta` at its upper bound in all structures (exp112; exp114 tests this), infnum+age vs non-monotone infnum unresolved, take 0.6 as headline.

## Next

- Anchor `m` externally (ROTAHOST IgG response by maternal-antibody level, or other seroresponse-by-maternal-IgG data), since it moves the best-case result by about 15–20 points.
- Examine why the 6-month booster adds more over the 9-month one at `m = 0.70` than at 0.43.
- Await exp114 (wide `base_beta` bound) before settling the structure; if the ranking changes, rerun this on the new ridges.

## Artifacts

- `run.py` — grid runner (loads the exp113 `profile_ve.jsonl` ridges, exp103 helpers, exp106's `pop_model_hist.py`; `M = 0.70`); `analyze.py` — tables and figure.
- `outputs/raw_results.jsonl` (2,700 runs), `outputs/ve_results.csv`, `outputs/analysis.txt` (all numbers quoted above), `outputs/run_exp115.log`.
- `figures/malawi_m070_ridges.png` — left: <2y symptomatic VE vs course take by multiplier (coverage 0.89, FOI ×1; dotted line 75%); middle and right: booster rules at primary 0.664 (9 mo, MCV1 0.89), <2y symptomatic and 6-23m all-infection VE.
