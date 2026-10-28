# Exp 104 — Sensitivity of population impact and booster to the maternal take ratio `m`

**Date:** 2026-10-27.

**Question.** [Exp103](../103_population_impact_booster_maternal_ridges/SUMMARY.md) fixed `m = 0.43` (take in
maternally-immune infants = `m` × take in unprotected infants). Exp101 found `m` not identified by VE and exp103 found
Malawi's course take capped near 0.78 by `m` and the ~3-month maternal duration. How much do the exp103 impact and
booster numbers move with `m` = 0.25, 0.43, 0.70, 1.0?

**Method.** No refit. The exp101/102 ridges (fitted at `m = 0.43`) are held fixed, `m` is changed in the population
model only, and per-dose `p_U` is re-solved so the **course take is unchanged** (`run_m_sens.py`, 5,472 runs on zebra,
283 s). Booster take 0.85 (booster `p_M = m × 0.85`), 6-month booster, booster coverage = primary coverage. Grid:
course takes {0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.98} (+ each India seed's fitted take), all site coverages, FOI ×1 and ×0.7.
Because the ridges were fitted at 0.43, this answers "what does `m` change downstream of a fixed ridge", not "what would the
fit look like at another `m`" (a refit could shift the susceptibility and symptom parameters).

**Result.** At a fixed course take, `m` barely changes Malawi impact but sets how high the course take can go: the feasible
cap is ~0.50 / 0.75 / 0.90 / 0.98 at `m` = 0.25 / 0.43 / 0.70 / 1.0 (median over seeds), so the best Malawi case (coverage 0.89,
FOI ×0.7) is 57% / 72% / 87% / 95% <2y symptomatic VE. India VE at the fitted take moves ~3 points per step of `m`
(TN 39→47%, Nair 55→65%, Chaudhary 58→68%, 6-23m, coverage 0.664) and the booster increment shrinks with `m`
(TN 26.6→25.0, Nair 23.5→20.1, Chaudhary 22.6→18.9 points).

![Malawi VE vs course take by m (feasibility cap), India VE vs m, India booster increment vs m](figures/m_sensitivity.png)

## Observations

1. **Malawi VE depends on the course take, not on `m`.** At take 0.6, coverage 0.89, FOI ×1, <2y symptomatic VE is
   53 [34, 54] at `m` = 0.43, 0.70 and 1.0 (identical to two digits). The curves in the left panel overlay. At `m` = 0.25 only
   2 of 6 seeds can reach take 0.6 (VE 51–52%); all 6 reach 0.5.
2. **`m` moves the feasibility cap, and with it the 75% question.** Seeds that cannot reach a given take at `m` = 0.43 can at
   0.70 (takes up to 0.90 for all six seeds) and 1.0 (up to 0.98). In the FOI ×0.7, coverage 0.89 grid the best <2y VE is
   72.5% at `m` = 0.43 (take 0.75), 87.4% at 0.70 (take 0.90) and 95.4% at 1.0 (take 0.98); at 0.25 it is 56.7% (take 0.6, two
   seeds feasible). So "75% unreachable in Malawi" (exp103 obs. 3) holds at `m` ≤ 0.43 and does not hold at `m` ≥ 0.70, where it
   needs a course take above ~0.78 (the curves cross 75% there, for the best seed at FOI ×0.7). At FOI ×1 this was not tabulated.
3. **India VE at the fitted course take rises with `m`.** Coverage 0.664, 6-23m symptomatic VE, median over 6 seeds, `m` =
   0.25 / 0.43 / 0.70 / 1.0: TN 39 / 41 / 44 / 47; Nair 55 / 58 / 61 / 65; Chaudhary 58 / 60 / 64 / 68. Why is not tested separately; the likely route is that a higher `m` puts more of the fixed course take on infants still maternally immune at the early doses, so more are protected at young ages. The fits' VE anchors were calibrated at `m` = 0.43, so a refit would shift these.
4. **India 75% target still needs a very high take.** Smallest swept course take reaching 75% 6-23m symptomatic VE at coverage 0.85
   (FOI ×1, median over seeds, all six seeds reach it at some swept take): TN 0.98 at `m` ≤ 0.70 and 0.90 at `m` = 1.0; Nair 0.98 / 0.90 / 0.90 / 0.90;
   Chaudhary 0.98 / 0.98 / 0.90 / 0.90. At the fitted take and coverage 0.85, Chaudhary at `m` = 1.0 is 75 [73, 77]; TN reaches 53 [52, 54].
5. **Booster increment shrinks as `m` grows**, because a higher `m` raises no-booster VE (obs. 3) and leaves less for the booster to add.
   6-month, coverage 0.664, booster take 0.85, all-infection 6-23m increment, `m` = 0.25 / 0.43 / 0.70 / 1.0: TN 26.6 / 26.3 / 25.7 / 25.0;
   Nair 23.5 / 22.7 / 21.5 / 20.1; Chaudhary 22.6 / 21.8 / 20.5 / 18.9. Malawi goes the other way, 20.2 / 20.6 / 22.8 / 25.1
   (the `m` = 0.25 value uses only the 2 seeds that can reach take 0.6). The TN > Nair > Chaudhary ordering of increments from exp103 holds at every `m`
   that was run for India, so the ridge dependence is robust to `m`.
6. **India's exp103 numbers are modestly sensitive to `m`; the Malawi ceiling is very sensitive.** The India no-booster
   VEs move about ±3 points per step across 0.25–1.0 and the increments move ≤ 4 points; the Malawi ceiling moves from 57% to 95%.

## Acceptance

Usable as a sensitivity bound for exp103, with these caveats: (a) no refit, so ridge parameters stay at their `m = 0.43`
values; (b) course take is held fixed (the exp101/102 convention), so `m` changes only how the fixed course take is distributed across doses and maternal status; (c) `m` at 0.25 is
infeasible for most Malawi seeds at take 0.6, so those Malawi numbers use 2 seeds. The conclusion that the Malawi 75% result depends on `m` and the
~3-month maternal duration should be carried into any Malawi impact claim; the India results can be quoted with ±3 points for `m` in 0.25–1.0.

## Next

- Refit Malawi infnum+age at `m` = 0.70 (the feasibility cap and the fitted maternal duration may both move).
- Anchor `m` externally (ROTAHOST IgG response by maternal-antibody level, or other seroresponse-by-maternal-IgG data) rather than by VE.
- MMR-proxy booster coverage, still untested from exp103. (The booster is a single dose assumed more immunogenic than the primary doses; its take is swept over 0.75–0.95 by design.)
- Bangladesh impact and booster once its VE anchor fit is resolved (exp102).

## Artifacts

- `run_m_sens.py` — grid runner (loads exp103's `pop_model.py`/`run.py`); `analyze_m_sens.py` — tables and figure.
- `outputs/m_sens_raw.jsonl` (5,472 runs), `outputs/m_sens_ve.csv` (VE by site, `m`, coverage, take, FOI), `outputs/m_sens_analysis.txt`
  (all numbers quoted above), `outputs/run_m_sens.log`.
- `figures/m_sensitivity.png` — left, Malawi <2y symptomatic VE vs course take by `m`; middle, India 6-23m VE vs `m`; right, India booster increment vs `m`.
