# Exp 107 — Malawi VE ceiling: course take or natural protection?

**Date:** 2026-10-28.

**Question.** [Exp103](../103_population_impact_booster_maternal_ridges/SUMMARY.md) found Malawi's population <2y symptomatic VE capped near 70–73% and split into two exp101 clusters (≈53% and ≈34%). Is
the ceiling set by the course take or by weak natural protection in the fitted parameters? Counterfactuals on the exp101 infnum+age ridge (6 seeds, `m = 0.43`, 2-dose, no booster): same course take, with the natural-protection settings changed.

**Method.** `run.py`: scenarios `orig` (fitted); `m2half` (order-2 symptom multiplier ≤ 0.5); `m2zero` (order-2 and order-3+ multipliers 0, the first-infection-only limit); `susstrong`
(`sus_after_1 ≤ 0.3`, `sus_r2, sus_r3 ≤ 0.1`, symptoms as fitted). The symptom multipliers act only in post-processing, so those three share one simulation; `susstrong` re-simulates. Course take 0.5/0.6/0.7/0.75, coverage 0.664/0.89, FOI ×1/×0.7;
VE is relative to the same scenario at coverage 0. 216 simulations, 6 min (serial). Cluster A = the four seeds with order-2/3+ multipliers ≈ 0 (seeds 1, 2, 3, 5); cluster B = the two with order-2 multiplier ≈ 0.9 (seeds 20260817, 4).
These are counterfactuals; they no longer fit the MAL-ED natural history.

**Result.** The ceiling is set by take, not natural protection. In cluster A, VE is 89% of the course take under the fitted parameters and does not move when the symptom multipliers are changed
(<2y 53% at take 0.6 in all three symptom scenarios); stronger protection against re-infection adds about 3 points (56%). In cluster B, setting the order-2/3+ symptom multipliers to 0 raises VE from 34% to 49% at take 0.6 (57% → 81% of take),
which accounts for most of the gap to cluster A. The best case (coverage 0.89, FOI ×0.7, take 0.75) stays at 73% under the symptom changes and rises to 79% with strong susceptibility protection.

![Malawi <2y symptomatic VE vs course take by natural-protection scenario, clusters A and B](figures/natural_protection.png)

## Observations

1. **Cluster A is take-limited.** <2y symptomatic VE at coverage 0.89, FOI ×1: take 0.5/0.6/0.7/0.75 gives 44/53/63/67% in all three symptom scenarios, about 0.89× take throughout; the remaining gap to VE = take comes from herd-inclusive dynamics and the coverage cascade, not tested separately.
2. **Cluster B's shortfall is the order-2 symptom multiplier.** At take 0.6: `orig` 34, `m2half` 38, `m2zero` 49, `susstrong` 39 (cluster B medians). So the weak-protection seeds differ from cluster A mainly in a parameter, the second-infection symptom probability, that the data do not pin down (see below).
3. **Stronger infection protection helps modestly.** `susstrong` raises all-infection VE substantially (<2y, take 0.6: 36 → 48% cluster A, 27 → 39% cluster B) but symptomatic VE by only 3–5 points, because the fitted symptom structure already concentrates symptoms in first infections.
4. **Take is the only lever that moves the ceiling.** Max over seeds at coverage 0.89, FOI ×0.7, take 0.75: `orig`/`m2half`/`m2zero` 73%, `susstrong` 79%. Reaching 75% on the symptom side needs take above the 0.75 limit that `m = 0.43` allows (exp104: ~0.78–0.80 reaches 75% for the best seed).
5. **Identifiability.** The two clusters fit the pre-vaccine data and the VE anchor equally well (exp101: joint logL −4148.9/−4149.2 for cluster B vs −4150 to −4152 for A; VE 0.38 and 0.59 both inside the 0.494 ± 0.125 anchor), yet the fitted susceptibility parameters spread widely
   even among cluster-A seeds (`sus_after_1` 0.27–0.57, `sus_r2` 0.04–0.33, `sus_r3` 0.19–0.69 for seeds 1, 3, 5; seed 2 is at 0.98, 0.49, 0.00). The order-2 symptom multiplier moves population VE at take 0.6 by about 15 points (34 → 49%) between clusters, so Malawi's impact is not identified from the current data to better than roughly 34–53% <2y.

## Acceptance

Supports the statement that Malawi's VE ceiling is set mainly by the course take (and so by `m` and the maternal duration), with natural protection mattering only for the weak order-2 protection seeds. It does not resolve which cluster is right; Malawi impact numbers should be quoted as a range across clusters until the order-2 symptom parameters are constrained.

## Next

- Profile the order-2 symptom multiplier: fix it on a grid (0, 0.25, 0.5, 0.75, 1), refit the rest, and compare joint logL and VE, to quantify the identifiability rather than infer it from six seeds.
- Check whether the `m = 0.70` refits (exp101 `m070` outputs, in progress) keep the same two-cluster split.
- Look for data that bear on second-infection symptom probability in Malawi or similar settings.

## Artifacts

- `run.py` — counterfactual runner; `analyze.py` — tables and figure; `outputs/raw_results.jsonl` (all runs), `outputs/ve_results.csv`, `outputs/analysis.txt` (all numbers quoted), `outputs/run_exp107.log`.
- `figures/natural_protection.png` — <2y symptomatic VE vs course take by scenario, clusters A (left) and B (right), coverage 0.89, FOI ×1; dotted line is VE = take.
