# Exp 113 — Order-2 symptom multiplier profile at m = 0.70

**Date:** run 2026-10-30/31; written 2026-11-02.

**Question.** [Exp110](../110_malawi_order2_profile_converged/SUMMARY.md) profiled the Malawi order-2 symptom multiplier at `m = 0.43`, where `m` (take in maternally protected infants = `m` × take in unprotected infants) is a proxy assumption (ROTAHOST IgG quartiles) that VE does not identify (exp101). Does the exp110 conclusion (data favour multiplier 0.75–1.0; 0 and 0.25 rejected;
dip at 0.25) depend on `m`? [Exp109](../109_malawi_m070_refit/SUMMARY.md) had refitted at `m = 0.70` but only with the unconverged search.

**Method.** Exp110 repeated at `m = 0.70`: `symp_r2` fixed at 0, 0.25, 0.5, 0.75, 1.0; `ve` and `shape` modes; 3 new seeds (21–23); 30 fits on zebra at the exp110 search effort (popsize 25, ≤150 generations); warm starts = exp109 `m = 0.70` free fits plus the exp110 fits at the same multiplier. Launched automatically when exp112 finished
(`launch_after_112.sh`).

**Result.** The profile is essentially the same at `m = 0.70` as at `m = 0.43`. Best-of-3 logL differs from exp110 by at most 0.18 log-units at every point (−0.03 to +0.18 in `ve` mode, 0.00 to +0.11 in `shape`), VE at each multiplier is within 0.006 (0.596, 0.497, 0.436, 0.395, 0.366 against 0.590, 0.492, 0.431, 0.394, 0.366), and the dip at 0.25 persists. What changes is the per-dose take: p_U at the
best fits is 0.49–0.50 (0.71–0.74 at `m = 0.43`), because a higher `m` lets the same course take (0.6) be reached with a lower per-dose take.

![Profile logL (ve and shape modes) and cohort VE against the fixed order-2 multiplier at m = 0.43 and 0.70](figures/profile_m070_vs_m043.png)

## Observations

1. **Same shape, same ranking.** Deficit to the best (multiplier 1.0), `ve` mode, 2×ΔlogL: 0.75: 4.2; 0.5: 11.5; 0.0: 15.7; 0.25: 22.2 (exp110 at `m = 0.43`: 4.0, 11.4, 15.3, 22.1). `shape` mode: 4.5, 12.4, 16.1, 23.4. The optimum is again at the upper bound of 1.0.
2. **Seeds agree.** Per-seed spread 0.00–0.10 log-units at every point at `m = 0.70`.
3. **Other parameters are also unchanged.** Maternal duration 97–106 d (97–105 at `m = 0.43`), `sus_after_1` ≈ 1.0, `sus_r2` 0.10–0.26. The only systematic change is p_U (item above) and `maternal_efficacy` varying 0.56–0.70 with no trend.
4. **Implication.** The order-2 multiplier result is insensitive to `m` in 0.43–0.70, so `m` matters downstream (the take cap, which rises from about 0.75 to about 0.90 at `m = 0.70` in exp104; and the impact numbers at the cap) rather than for the natural-history or VE fit.
5. **Course take 0.6 is feasible at `m = 0.70`** (p_U 0.50 solves it); the cap itself and the impact at higher takes were not recomputed here.

## Acceptance

Usable as evidence that the exp110 profile conclusion (multiplier weakly identified, high end favoured, low end rejected, boundary optimum, unexplained dip) holds at `m = 0.70`. Only `m` of 0.43 and 0.70 were tested, and this is infnum+age only. Does not by itself give the `m = 0.70` Malawi impact (not yet run).

## Next

- Rerun the Malawi impact and booster grids (exp111) on these `m = 0.70` ridges, where the take cap is looser; this is the only place `m` is expected to matter (needs `M_FIX` made a parameter in the exp111 runner).
- Anchor `m` externally (ROTAHOST IgG response by maternal-antibody level or other seroresponse-by-maternal-IgG data).

## Artifacts

- `run_one_profile.py` — one constrained fit at `m = 0.70`; `run.py` — shard runner; `launch_after_112.sh` — waiter that started the shards; `analyze.py` — tables and figure.
- `outputs/profile_ve.jsonl`, `outputs/profile_shape.jsonl` (15 fits each), `outputs/analysis.txt` (numbers quoted), `outputs/launch_after_112.log`, `outputs/run_shard{0..3}.log`.
- `figures/profile_m070_vs_m043.png` — logL (`ve`, `shape`) and cohort VE against the fixed multiplier, `m = 0.43` (exp110) and `m = 0.70`.
