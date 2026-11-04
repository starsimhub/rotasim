# Exp 118 — Diagnosis of the dip in the order-2 symptom multiplier profile (Malawi, infnum+age, m = 0.43)

**Date:** run 2026-11-03; written 2026-11-04.

**Question.** [Exp110](../110_malawi_order2_profile_converged/SUMMARY.md) and [exp116](../116_malawi_order2_profile_wide_beta/SUMMARY.md) found the profile logL at `symp_r2` = 0.25 is 3.4–3.6 units worse than at 0, though it rises to the bound at 1.0. Is that a search miss at 0.25, or a feature of the likelihood?

**Method.** `shape` mode, one seed (51), 15 fits on zebra (31–59 min, all 150 generations, `run.py`, 4 shards). The whole initial population is jittered (sd 3% of the bound range) around one exp116 solution, so each fit continues from a known branch: A = the r2 = 0 solution (`sus_after_1` 0.36), B = the r2 = 0.5 solution, C = the r2 = 0.25 solution. Multipliers 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4 on A and B, plus 0.25 on C (`run_one_profile.py`).

**Result.** The dip is a real, smooth feature of the profile, not a search miss. At 0.25 all three branches reach −4154.70 to −4154.73, within 0.05 of exp116's −4154.75. Branches A and B agree within 0.3 logL at every multiplier from 0.05 to 0.3. Between 0 and 0.4 the profile is a smooth trough with its minimum near 0.2 (−4155.0), 3.9 below r2 = 0 (−4151.1) and 13.7 below r2 = 1.0 (−4141.3); r2 = 0.4 on branch B (−4151.6) is already back at the r2 = 0 level.

![Profile logL, sus_after_1 and base_beta against the fixed multiplier, exp118 branches over the exp116 best fits](figures/dip_diagnosis.png)

## Observations

1. **No search miss.** Nothing in exp118 beats exp116 at 0.25 by more than 0.05 (branch A −4154.73, B −4154.70, C −4154.70 against −4154.75). Closing the 3.6-unit dip would need a gain about 70 times larger. Branches started from different basins converge to the same logL.
2. **No crossover of two basins in this range.** The earlier proposal (sus_after_1 ≈ 0.36 at r2 = 0 against ≈ 1.0 elsewhere) predicted A to fall and B to rise with a crossing. Instead both sit at `sus_after_1` 0.99–1.00 from 0.05 to 0.3, and A − B ranges from −0.3 to 0.0.
3. **r2 = 0 is not a separate regime in logL.** Continuing branch A from r2 = 0 to 0.05 moves `sus_after_1` from 0.36 to 0.99 for a loss of only 1.0 logL (−4151.13 → −4152.15), and branch B at 0.05 is −4151.83. So `sus_after_1` is nearly flat in logL at small multipliers, and r2 = 0 is the end of one smooth curve (0 to 0.2) rather than a different optimum.
4. **The trough comes from the order-2 symptom probability, not from any parameter jumping.** `base_beta` rises smoothly with the multiplier (0.58–0.80 at 0.05 to 1.44 at 0.4 on B; exp116 0.55 at 0 to 2.21 at 1.0). Age-symptom scale and `sus_r2` trade off over wide ranges with no change in logL (r2 = 0.25: p_symp_age 0.34/0.62/0.95 on A and B, 0.24/0.44/0.68 on C, same −4154.70; `sus_r2` 0.28–0.30). I did not identify which term of the likelihood has its worst fit near r2 = 0.2, so the cause of the trough is still not explained.
5. **One bad basin.** Branch A at 0.4 ended at `base_beta` 5.96 (the upper bound), `sus_after_1` 0.20 and 171 d of maternal protection, −4158.15, 6.5 below branch B at the same multiplier. That is an optimiser failure on one branch (continuation fell into a bound-limited basin), not a feature of the profile; B at 0.4 is the value to use.
6. **The profile is not concave.** Local maxima at r2 = 0 (−4151.1) and at the bound 1.0 (−4141.3), minimum near 0.2. Likelihood-ratio reasoning from exp116 (deficits against 1.0) is unaffected, since 0–0.4 are all rejected (2×ΔlogL ≥ 20); but a profile-CI procedure that assumes a single maximum would be misleading.

## Acceptance

Usable as evidence that exp116's profile is complete across 0–0.4 and that the dip is genuine and smooth, so exp116's conclusions (optimum at the bound, ≤ 0.5 rejected) stand. Not usable as an explanation of why the trough exists. One seed per fit, shape mode only; the `ve` mode and r2 between 0.4 and 0.5 were not rerun. Conditional on `m = 0.43`.

## Next

- Explain the trough: split the shape logL by age bin at r2 = 0, 0.2 and 0.5 to find where the fit is worst, or fix `symp_r3` as well (the order-3 term is `symp_r2` × `symp_r3` and is pinned near zero here).
- Widen the `symp_r2` bound above 1 only if there is a biological case for second infections being more symptomatic than first.

## Artifacts

- `run_one_profile.py` — one continuation fit; `run.py` — shard runner; `analyze.py` — tables and figure.
- `outputs/dip_fits.jsonl` — 15 fits; `outputs/analysis.txt` — all numbers quoted above; `outputs/run_shard{0..3}.log` — shard logs.
- `figures/dip_diagnosis.png` — left: shape-mode logL against the multiplier (exp116 best black, exp118 branches A/B/C); middle: `sus_after_1`; right: `base_beta` (log axis).
