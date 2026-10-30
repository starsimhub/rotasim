# Exp 110 — Converged profile of the order-2 symptom multiplier (Malawi, infnum+age, m = 0.43)

**Date:** 2026-10-30.

**Question.** [Exp108](../108_malawi_order2_symptom_profile/SUMMARY.md) profiled the Malawi order-2 symptom multiplier (`symp_r2`, the symptom probability of a second infection relative to a first) and found it
poorly determined, but its optimiser had not converged (seeds disagreed by several log-units and constrained fits beat the free fits). With a harder search (popsize 25, up to 150 generations, initial
population seeded with the 8 best solutions known from exp101/108), is the multiplier identified?

**Method.** Same objective, parameterisation and bounds as exp108 (`run_one_profile.py` here changes only the search effort and the warm start). `symp_r2` fixed at 0, 0.25, 0.5, 0.75, 1.0; two modes
(`ve`: natural-history shape plus the Madhi VE anchor; `shape`: natural-history shape only); 3 new seeds (11, 12, 13) each; 30 fits on zebra, 27–73 min each (`run.py`, 4 shards). All 30 fits ran for the full
150 generations (no early stop).

**Result.** The multiplier is weakly identified, and the data favour the high end. With the search converged, the 3 seeds at each value agree to within 0.9 log-units (spread 0.01–0.94, against several units in exp108), and the best-of-3 profile logL
rises from −4154.9 (0.25) to −4143.8 (1.0) in `ve` mode (−4155.7 to −4143.1 in `shape`). The best fit at each value is 0–5 log-units better than exp108's (largest gain at 1.0, +5.3 in `ve` mode), and the best fits (1.0) beat the exp101 free-fit best by 5.1 log-units in both
modes (−4143.8 vs −4148.9; −4143.1 vs −4148.2). Cohort VE follows the multiplier (0.59 at 0 to 0.37 at 1.0).

![Profile logL (ve and shape modes, exp110 vs exp108 fits) and cohort VE against the fixed order-2 symptom multiplier](figures/profile_converged.png)

## Observations

1. **Search now converged.** Per-seed spread in `ve` mode: 0.01, 0.74, 0.45, 0.14, 0.38 (r2 = 0 … 1); in `shape` mode: 0.02, 0.85, 0.94, 0.17, 0.06. Exp108's grey crosses in the figure sit 0–6 units below. The earlier "unidentified" reading was partly an optimiser artefact.
2. **Earlier free fits were unconverged.** The best exp101 free fits (−4148.9 `ve`, −4148.2 `shape`) are beaten by the r2 = 0.75 fits (−4145.8, −4145.4) and by r2 = 1.0 (−4143.8, −4143.1). So exp101's free fits were not at the optimum, and its two clusters A (multiplier ≈ 0) and B (≈ 0.9) should not be read as the only solutions.
3. **The profile favours high multipliers.** Deficit against the best (r2 = 1.0), `ve` / `shape`, as 2×ΔlogL: r2 = 0.75: 4.0 / 4.7; 0.5: 11.4 / 12.5; 0.0: 15.3 / 16.1; 0.25: 22.1 / 23.5 (a chi-square on 1 df has 3.84 at 95% and 6.63 at 99%). Read as likelihood-ratio tests, 0.75 is borderline and 0.5 and below are rejected. The objective is a composite (shape terms plus a VE anchor), not a
   true likelihood, so these are indicative thresholds only.
4. **The optimum is at the parameter bound.** `symp_r2` is bounded to [0, 1] (order-2 symptoms no more likely than order-1) and r2 = 1.0 is the best point, so the likelihood may keep rising beyond 1; this experiment cannot say. The result is "second infections as symptomatic as first", not an interior estimate.
5. **The profile is not monotone.** r2 = 0.25 is 3.4 (`ve`) / 3.8 (`shape`) log-units worse than r2 = 0, in all 6 sets of 3 seeds, so this is not search noise from a single run. The r2 = 0 fits also differ structurally (exactly zero symptoms from order 2 onward, because order-3+ = `symp_r2 × symp_r3`;
   in `shape` mode `sus_after_1` is 0.55 vs ≈ 1.0 at every other value). Why the dip exists was not diagnosed.
6. **The VE anchor is not what discriminates.** The VE-term cost (joint − natural-history logL) is small and flat: 0.29 at r2 = 0, 0.0 at 0.25, 0.13 at 0.5, 0.32 at 0.75, 0.52 at 1.0 (`outputs/analysis.txt`; best fit per value). The preference for high multipliers comes from the natural-history data. Madhi's 95% CI (24.9–73.9%) contains the VE at every fixed value
   (0.37–0.59), so the VE anchor alone cannot choose among them.
7. **Other parameters barely move across the profile (`ve` mode, best fits).** `p_U` 0.71–0.74, mean maternal duration 97–105 d, `sus_after_1` ≈ 1.0, `sus_r2` 0.11–0.26, `sus_r3` ≤ 0.03. So the maternal-duration/take-cap results of exp103/104 are not sensitive to where on the profile the fit sits; what changes is VE (0.59 → 0.37) and the symptom structure.
8. **What this does to the Malawi impact numbers.** The previous Malawi exp103/105/106 results used medians over exp101's 6 seeds, which mixed the two clusters, with the lower cluster (VE ≈ 0.38) called the cleaner. This profile points to that cluster (VE 0.37–0.39 at r2 0.75–1.0) as the better-supported one, but the impact grids have **not** been rerun on these fits.

## Acceptance

Usable as evidence that the order-2 symptom multiplier is only weakly identified, with the optimum at the upper bound (high end favoured, low end 0–0.25 disfavoured), and that earlier unconstrained fits were not converged. Not usable as a point estimate of the multiplier (boundary optimum, unexplained
non-monotonicity at 0.25, composite objective, 3 seeds per point). Conditional on `m = 0.43` and the exp101 infnum+age structure; the model comparison against `monotone` and `age_binned` has not been redone with this search effort.

## Next

- Re-fit infnum+age free (all parameters) from the r2 = 1.0 solution to confirm the global optimum and check whether it sits at the bound, and repeat the search for the `monotone` and `age_binned` structures at the same effort (the 9–12 log-unit gaps in exp101 are now comparable to the search noise found here).
- Rerun the Malawi population impact, booster and VE-vs-data results (exp103/105/106) on these converged ridges (r2 ≈ 0.75–1.0) in place of exp101's mixed-cluster medians.
- Diagnose the dip at r2 = 0.25 (extra restarts, or fix `symp_r3` as well).
- Repeat the profile at `m = 0.70`; consider widening the `symp_r2` bound only if there is a biological case for second infections being more symptomatic than first.

## Artifacts

- `run_one_profile.py` — one constrained fit (warm start from exp101/108); `run.py` — shard runner; `analyze.py` — tables and figure.
- `outputs/profile_ve.jsonl`, `outputs/profile_shape.jsonl` — 15 fits each (parameters, logL, VE, wall time); `outputs/analysis.txt` — all numbers quoted above; `outputs/run_shard{0..3}.log` — shard logs.
- `figures/profile_converged.png` — left and middle: logL against the fixed multiplier in `ve` and `shape` mode (exp110 blue, best of 3 black, exp108 grey crosses, exp101 free-fit best dashed); right: cohort VE against the multiplier with Madhi's 95% CI band.
