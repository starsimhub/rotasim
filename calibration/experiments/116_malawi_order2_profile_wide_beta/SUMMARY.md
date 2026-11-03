# Exp 116 — Order-2 symptom multiplier profile with the `base_beta` bound widened (Malawi, infnum+age, m = 0.43)

**Date:** run 2026-11-02/03; written 2026-11-03.

**Question.** [Exp110](../110_malawi_order2_profile_converged/SUMMARY.md) profiled the order-2 symptom multiplier (`symp_r2`) with `base_beta` capped at 1.5. [Exp114](../114_malawi_model_comparison_wide_beta/SUMMARY.md) showed infnum+age wants `base_beta` of about 2.1 when the cap is lifted (+1.9 logL). Does the profile over `symp_r2` change shape or location when the cap is 6.0?

**Method.** Exp110 repeated with one change: `B.BASE_BOUNDS[0]` widened from log 1.5 to log 6.0 (`run_one_profile.py`). `symp_r2` fixed at 0, 0.25, 0.5, 0.75, 1.0; `ve` and `shape` modes; 3 new seeds (41–43); 30 fits on zebra, 24–84 min each, all 150 generations (`run.py`, 4 shards; `launch_chain.sh` ran this and then [exp117](../117_malawi_impact_wide_beta/SUMMARY.md)). Warm starts: the exp110 fits at the same multiplier, the exp114 infnum+age free fits, and the best other exp110 fits.

**Result.** The profile keeps its shape and location; the optimum is still the upper end of the multiplier. Best-of-3 logL (`ve`) rises from −4154.8 (0.25) to −4141.8 (1.0); `shape` −4154.8 to −4141.3. Gains over exp110 are 0.0 at 0 and 0.25, 0.3 at 0.5, 1.2 at 0.75 and 1.9 at 1.0 (`shape`: 0.0, 0.1, 0.3, 1.1, 1.8). The fitted `base_beta` rises with the multiplier, 0.64 at 0 to 2.15 at 1.0, now interior at every value. The multiplier 0.75 is further from the optimum than in exp110 (2×ΔlogL 5.5 `ve` / 6.0 `shape`, against 4.0 / 4.7).

![Profile logL (ve and shape modes, exp116 vs exp110 fits) and cohort VE against the fixed order-2 symptom multiplier](figures/profile_wide_beta.png)

## Observations

1. **Seeds agree.** Per-value seed spread in `ve` mode: 0.00, 0.03, 0.02, 0.17, 0.07 (r2 = 0 … 1); `shape`: 0.00, 0.06, 0.09, 0.04, 0.07.
2. **Deficit against the best (r2 = 1.0), as 2×ΔlogL, `ve` / `shape`:** 0.75: 5.5 / 6.0; 0.5: 14.7 / 15.5; 0: 19.2 / 19.6; 0.25: 26.0 / 26.8 (chi-square 1 df: 3.84 at 95%, 6.63 at 99%). Read as likelihood-ratio tests, 0.75 now falls outside the 95% line (it was inside in exp110) and 0.5 and below are rejected. The objective is a composite, so these are indicative only.
3. **The optimum is still at the parameter bound.** `symp_r2` is bounded to [0, 1] and 1.0 is the best point (`order_mult` [1, 1, 0.05]). The best constrained fits (−4141.84, −4141.33) are within 0.1 of the exp114 free infnum+age fits (−4141.91, −4141.45), so the free optimum sits at the bound too.
4. **The dip at 0.25 persists.** r2 = 0.25 is 3.4 (`ve`) / 3.6 (`shape`) log-units worse than r2 = 0, as in exp110 (3.4 / 3.8), with seed spread ≤ 0.06. It is not caused by the `base_beta` cap. Why it exists remains undiagnosed.
5. **`base_beta` moves with the multiplier.** Best `ve` fits: 0.64, 1.04, 1.62, 1.97, 2.15 at r2 = 0 … 1 (`shape`: 0.55, 1.08, 1.62, 1.91, 2.21). Lower order-2 symptom probability needs lower transmission to keep the same case age distribution. The cap of 1.5 therefore bit at r2 ≥ 0.5, where the gains are.
6. **Cohort VE follows the multiplier** (`ve` mode): 0.59, 0.49, 0.43, 0.40, 0.37; Madhi's 95% CI (24.9–73.9%) contains all of them, so the VE anchor still does not choose among values. Other parameters in the `ve` best fits: `p_U` 0.71–0.75, maternal duration 97–107 d, `sus_after_1` ≈ 1.0, `sus_r2` 0.15–0.28, `sus_r3` ≤ 0.02.

## Acceptance

Usable as evidence that the exp110 conclusion holds with `base_beta` unconstrained: the multiplier is weakly identified with the data favouring the top of its range (0.75 now borderline-to-rejected, 1.0 best at the bound, ≤ 0.5 rejected). Not usable as a point estimate (boundary optimum, unexplained dip at 0.25, composite objective, 3 seeds). Conditional on `m = 0.43` and the infnum+age structure.

## Next

- Malawi impact on these ridges: [exp117](../117_malawi_impact_wide_beta/SUMMARY.md) (done).
- Diagnose the dip at 0.25 (extra restarts, or fix `symp_r3` as well).
- Consider widening the `symp_r2` bound only if there is a biological case for second infections being more symptomatic than first.

## Artifacts

- `run_one_profile.py` — one constrained fit (widened bound, warm starts as above); `run.py` — shard runner; `launch_chain.sh` — launches the shards and then exp117; `analyze.py` — tables and figure.
- `outputs/profile_ve.jsonl`, `outputs/profile_shape.jsonl` — 15 fits each; `outputs/analysis.txt` — all numbers quoted above; `outputs/run_shard{0..3}.log`, `outputs/chain.log`, `outputs/launch_chain.log` — logs.
- `figures/profile_wide_beta.png` — left and middle: logL against the fixed multiplier in `ve` and `shape` mode (exp116 blue, best of 3 black, exp110 grey crosses, exp114 free-fit best dashed); right: cohort VE with Madhi's 95% CI band.
