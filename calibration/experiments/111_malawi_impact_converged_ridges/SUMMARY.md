# Exp 111 — Malawi population impact and booster on the exp110 converged ridges

**Date:** 2026-10-30.

**Question.** Exp103/105/106 reported Malawi impact as medians over the six exp101 seeds, which mixed two clusters (VE ≈ 0.59 and ≈ 0.38) from an unconverged optimiser. [Exp110](../110_malawi_order2_profile_converged/SUMMARY.md)
produced converged fits at fixed order-2 symptom multipliers (`r2` = 0, 0.25, 0.5, 0.75, 1.0; 3 seeds each) and found the data favour the high end (0.75–1.0). What do the Malawi impact and booster numbers become on these ridges, and how much do
they depend on `r2`?

**Method.** The 15 exp110 `ve`-mode fits (infnum+age, `m = 0.43`) are the ridges. Population model: exp106's `pop_model_hist.py` (vector booster coverage; reduces to exp103's scalar case); 2-dose Rotarix at 6/10 wk, course take 0.6 (headline) and the exp103 take sweep 0.40–0.98;
primary coverage 0.40 / 0.664 / 0.85 / 0.89; FOI ×1 / ×0.85 / ×0.7 (impact grid). Booster: single dose at 6 or 9 months, take 0.85, primary coverage 0.664 and 0.89, four coverage rules: `primcov` (booster coverage = primary coverage, exp103), and at MCV1 = 0.89 `blind`, `anydose` (d ≥ 1), `series` (d = n) as in exp106.
Unvaccinated reference = same layout at coverage 0. 2,700 runs on zebra (55 s, `run.py`). This script was not re-validated against exp103 here; the model's reductions were checked in exp103/106.

**Result.** On the converged ridges Malawi impact is lower than the exp101-mixed medians and depends strongly on `r2`. At `r2` = 0.75–1.0, take 0.6, coverage 0.89, FOI ×1, <2y symptomatic VE is 36% and 34% (53.9% at `r2` = 0, 45% at 0.25), essentially the old lower cluster (33.9–35.1%, exp103).
The feasible take cap and the 75% result are unchanged in kind: the best case (coverage 0.89, FOI ×0.7, highest feasible take 0.70–0.75) is 43–50% at `r2` = 0.75–1.0 and reaches 71% only at `r2` = 0. A booster at MCV1 coverage adds 15–24 points of 6-23m all-infection VE depending on the coverage rule and primary coverage.

![Malawi <2y symptomatic VE vs course take by r2 (no booster); booster VE by coverage rule at primary 0.664 (symptomatic <2y and all-infection 6-23m)](figures/malawi_converged_ridges.png)

## Observations

1. **Seeds now agree.** Within each `r2`, the 3 seeds give <2y symptomatic VE within about 1 point at take 0.6 (up to 4 points at the take cap, where one seed's cap is lower; ranges in `outputs/analysis.txt`); the old six-seed spread (34–54%) was the optimiser's cluster split.
2. **No-booster VE falls with `r2`.** Take 0.6, FOI ×1, <2y symptomatic VE, coverage 0.664 / 0.89: `r2` 0: 43.8 / 53.9; 0.25: 36.7 / 45.3; 0.5: 32.0 / 39.7; 0.75: 29.2 / 36.2; 1.0: 27.3 / 34.0 (medians; <12m symptomatic and 6-23m all-infection in the analysis file). 6-23m all-infection VE is flat from 0.5 to 1.0 (21.5–21.7% at coverage 0.664; 26.8–27.0% at 0.89), so the symptom multiplier moves symptomatic VE but not infection VE much beyond 0.5.
3. **The best-supported ridges reproduce the old lower cluster.** At `r2` = 1.0, coverage 0.89, 34.0% against 33.9% and 35.1% for the two old B seeds (exp103); the "34% is the cleaner value" statement from exp103 now has a converged fit behind it. The upper cluster (53–54%) corresponds to `r2` ≈ 0, which exp110 disfavours by 7.6 log-units.
4. **Take cap and 75% target.** Maximum feasible course take is 0.70–0.75 at every `r2` (maternal duration 97–105 d, `m = 0.43`), as in exp103/104. Best no-booster <2y symptomatic VE (coverage 0.89, FOI ×0.7, at that take): 71% at `r2` 0, 61% (0.25), 49% (0.5), 46–50% (0.75; one seed 45.5), 43–47% (1.0). Raising `m` would lift the cap (exp104) but this was not rerun here.
5. **Check against Madhi (no booster, take 0.6).** <12m symptomatic VE at coverage 0.664 / 0.89: 29.6 / 36.7 (`r2` 0.75), 26.8 / 33.4 (1.0). Inside the CI (24.9–73.9%), below the point estimate (49.4%); the 1.0 value at coverage 0.664 is close to the lower limit. The cohort (direct) VE of these fits is 0.36–0.39, also below 0.494 but inside the CI (exp110).
6. **Booster, 9 months, primary 0.664, `r2` = 0.75–1.0.** <2y symptomatic VE no booster 29 / 27% → `series` 39 / 37, `anydose` 42 / 41, `blind` 48 / 46, `primcov` 43 / 41. 6-23m all-infection increments (take 0.85): `series` +15.5, `anydose` +19.4, `blind` +24.4, `primcov` +18.2. Primary 0.89 (MCV1 0.89, so `blind` = `primcov`): <2y symptomatic VE 36 / 34% → 53 / 51 (`blind`), 52 / 49 (`anydose`), 50 / 48 (`series`); all-infection increments +23.8 (`blind`), +22.3 (`anydose`), +20.9 (`series`).
7. **Rule ordering unchanged; increments slightly smaller than exp106.** Exp106's mixed-cluster Malawi medians gave `series` +17.5 (exp106) / `blind` +26.7 (exp105) at primary 0.664 (9 mo); here +15.5 / +24.4. The `blind` − `series` gap is 9 points, as in exp106 obs. 6. The 6-month booster adds 1–2 points more than 9 months (e.g. `series` 16.6 vs 15.5), the same direction as before.
8. **Booster increment is almost independent of `r2` for 0.5–1.0** (all-infection 15.3–15.7 `series`, 9 mo, primary 0.664), but larger at `r2` = 0 (17.6), because the no-booster VE is higher there.

## Acceptance

Usable as the Malawi impact and booster result for the infnum+age structure at `m = 0.43` with the order-2 multiplier at the data-favoured 0.75–1.0 (report `r2` = 1.0 as the headline and 0.75 as the alternative); `r2` ≤ 0.25 is disfavoured (exp110). Supersedes the Malawi rows of exp103/105/106 for this structure. Conditional on: (a) exp110's boundary optimum (the multiplier is capped at 1.0 and may prefer more);
(b) `m = 0.43` and the take cap that follows (not refit at `m = 0.70` here); (c) the infnum+age structure being the right one (the comparison with `monotone`/`age_binned` was not redone at the larger search effort); (d) course take 0.6 as the headline, with the data not pinning it; (e) 3 seeds per `r2` — the seeds agree because the fit is converged, not because the model class is certain; (f) booster take 0.85 and MCV1 2024 (0.89) as in exp105/106.

## Next

- Redo the exp110-style search for `monotone` and `age_binned` and a free infnum+age fit starting from the `r2` = 1.0 solution to confirm the optimum, then rerun this on whatever wins.
- Refit and profile at `m = 0.70`, where the take cap moves most (exp104).
- Forward-in-time run on the projected MCV1 (2025–2050).
- Decide the booster-coverage rule (any dose vs full series).

## Artifacts

- `run.py` — grid runner (loads the exp110 `profile_ve.jsonl` ridges, exp103 helpers and exp106's `pop_model_hist.py`); `analyze.py` — VE tables and figure.
- `outputs/raw_results.jsonl` (2,700 runs), `outputs/ve_results.csv`, `outputs/analysis.txt` (all numbers quoted above), `outputs/run_exp111.log`.
- `figures/malawi_converged_ridges.png` — left: <2y symptomatic VE vs course take by `r2` (coverage 0.89, FOI ×1; dotted line 75%); middle and right: booster rules at primary 0.664 (9 mo, MCV1 0.89), <2y symptomatic and 6-23m all-infection VE, one line per `r2`.
