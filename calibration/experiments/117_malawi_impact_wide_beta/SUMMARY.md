# Exp 117 — Malawi population impact and booster on the exp116 wide-`base_beta` ridges (m = 0.43)

**Date:** run 2026-11-03; written 2026-11-03.

**Question.** [Exp111](../111_malawi_impact_converged_ridges/SUMMARY.md) ran the Malawi impact and booster grid on ridges fitted with `base_beta` capped at 1.5. [Exp116](../116_malawi_order2_profile_wide_beta/SUMMARY.md) refitted those ridges with the cap at 6.0, which moved `base_beta` to 0.6–2.2. Do the impact numbers, or the 75% result, change?

**Method.** Exp111's grid unchanged (`run.py` differs only in reading the 15 exp116 `ve`-mode fits as ridges): 2-dose Rotarix at 6/10 wk, course take sweep (headline 0.6), primary coverage 0.40 / 0.664 / 0.85 / 0.89, FOI ×1 / ×0.85 / ×0.7; booster single dose at 6 or 9 months, take 0.85, rules `primcov`, `blind`, `anydose`, `series` at MCV1 0.89; 2,700 runs on zebra (47 s). Medians over 3 seeds.

**Result.** The impact numbers are essentially unchanged from exp111. With the multiplier at 0.75–1.0, no-booster <2 y symptomatic VE at coverage 0.89, take 0.6 is 36.2 / 33.9% (exp111: 36.2 / 34.0). With a 9-month booster at primary 0.89 it is 47.9–53.1% (exp111: 48.2–53.4). 75% is not reached at these multipliers (best case, FOI ×0.7, highest feasible take, coverage 0.89: 42–45% no booster).

![No-booster VE against course take by multiplier; symptomatic and all-infection VE by booster rule](figures/malawi_wide_beta_ridges.png)

## Observations

1. **No-booster <2 y symptomatic VE (coverage 0.89, take 0.6, FOI ×1), exp117 / exp111, by multiplier 0 / 0.25 / 0.5 / 0.75 / 1.0:** 53.9 / 53.9; 45.1 / 45.3; 39.5 / 39.7; 36.2 / 36.2; 33.9 / 34.0. Largest difference 0.2 points. At coverage 0.664: 43.8, 36.5, 31.9, 29.2, 27.3.
2. **Booster, <2 y symptomatic VE, 9 mo, primary 0.664 (none → full series / any dose / blind), multiplier 0.75:** 29.2 → 38.9 / 42.2 / 47.5 (exp111: 29.2 → 39.1 / 42.4 / 47.8). At primary 0.89: 36.2 → 50.2 / 51.4 / 53.1 (exp111: 36.2 → 50.5 / 51.7 / 53.4). Differences ≤ 0.4 points, all slightly lower.
3. **6-23 m all-infection booster increments** (9 mo, primary 0.664, multiplier 0.75–1.0): full series +15.5 to +15.6, any dose +19.4 to +19.5, blind +24.5.
4. **Take cap.** Highest feasible swept course take at coverage 0.89 is 0.70 for multipliers 0.5–1.0 in all seeds (exp111: 0.70 or 0.75 depending on seed), 0.70–0.75 at 0.25 and 0.75 at 0.
5. **Best case without a booster** (coverage 0.89, highest feasible take; FOI ×0.7 / ×1): multiplier 0: 70.4 / 67.8; 0.25: 60.3 / 58.2; 0.5: 48.9 / 47.5; 0.75: 45.0 / 43.9; 1.0: 42.3 / 41.3. Only the multiplier-0 ridge, which exp116 rejects, comes within 5 points of 75%.
6. **The best case is the one place that moved.** At multiplier 0.75 the no-booster best case (FOI ×0.7 / ×1) is 45.0 / 43.9, against exp111's 49.8 / 48.2 (range 45.5–49.8 across seeds). In exp111 one seed reached take 0.75 and the other two stopped at 0.70; here all three stop at 0.70, so the median no longer includes the 0.75 point. At multiplier 1.0 it is 42.3 / 41.3 against 42.9 / 41.5. The difference is the swept take grid, not a change in VE at a given take.

## Acceptance

Usable as evidence that the Malawi impact and booster results do not depend on the `base_beta` cap: exp111's VE at a given take, coverage and booster rule holds to within 0.5 points on ridges refitted with it widened (the best-case figures differ by up to 5 points at multiplier 0.75 because of the feasible-take grid, observation 6). The 75% target is still not reached at the data-favoured multipliers with or without a booster. Conditional on `m = 0.43` (the `m = 0.70` results of [exp115](../115_malawi_impact_m070/SUMMARY.md) were not refitted with the wide cap), `ve`-mode ridges, the infnum+age structure, and the boosted-coverage rules and take assumptions listed in exp106.

## Next

- Infnum ridge: run the same grid on the non-monotone infnum fit (30 d maternal duration) as a bracket against infnum+age.
- Refit the m = 0.70 profile (exp113) with the wide cap and rerun exp115, if a precise m = 0.70 number is needed, untested; given this result I'd expect small shifts.
- The remaining Next-list items from exp115 (anchor `m` externally; why the 6-month booster gains more at m = 0.70; any-dose versus full-series rule).

## Artifacts

- `run.py` — runner (exp111 with exp116 ridges); `analyze.py` — tables and figure.
- `outputs/raw_results.jsonl` (2,700 runs), `outputs/ve_results.csv`, `outputs/analysis.txt` (all numbers quoted), `outputs/run_exp117.log`.
- `figures/malawi_wide_beta_ridges.png` — left: no-booster <2 y symptomatic VE against course take by multiplier (dotted line 75%); middle: <2 y symptomatic VE by booster rule; right: 6-23 m all-infection VE by booster rule.
